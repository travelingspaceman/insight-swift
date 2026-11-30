import Accelerate
import Foundation

/// Hybrid retrieval over the prebuilt corpus: paragraph vectors, sentence
/// vectors, and BM25, fused with weighted Reciprocal Rank Fusion.
///
/// An `actor`, so nothing in the search path runs on the main actor. The
/// previous `VectorStore` was `@MainActor` and fetched all 22k SwiftData rows
/// per query, running a scalar cosine loop on the main thread; moving this off
/// the main actor is the single largest responsiveness win here, independent of
/// hybrid search.
///
/// ## Why three arms
///
/// Each covers a failure of the others, measured over 400 known-item queries
/// (nDCG@10, bucketed by where in the paragraph the answer sits):
///
///     answer position     paragraph arm   sentence arm
///     sentences 0-1           0.561           0.852
///     sentences 2-4           0.200           0.798
///     sentences 5+            0.082           0.749
///
/// The paragraph arm collapses for content late in a passage. That is only
/// partly truncation -- it persisted when the model's window went from 128 to
/// 512 tokens -- and mostly *dilution*: one pooled vector over a 200-word
/// passage is dominated by its overall topic and cannot represent a specific
/// claim in its sixth sentence. The sentence arm fixes that. BM25 covers proper
/// nouns and half-remembered wording, where embeddings are weakest.
///
/// ## Why RRF rather than score normalisation
///
/// Cosine sits in a narrow band; BM25 is unbounded and corpus-dependent. There
/// is no shared scale, and per-query min-max normalisation is brittle exactly
/// when one arm is uniformly weak -- the common case, since BM25 over a
/// free-form journal entry is mostly noise. RRF uses ranks only, so it needs no
/// calibration. What it gives up is score magnitude, which is why `.quote` mode
/// adds an explicit verbatim-phrase bonus.
public actor HybridSearchIndex {
    /// Candidates retrieved per arm before fusion.
    private static let candidatesPerArm = 200
    /// Sentences scored before max-pooling to parents. Larger than the paragraph
    /// budget because several sentences often share a parent.
    private static let sentenceCandidates = 600
    /// RRF constant. 60 is the standard value and the fused result is
    /// insensitive to it in the 20-100 range.
    private static let rrfK: Float = 60
    /// Flat bonus for an exact-phrase match in `.quote` mode.
    private static let phraseBonus: Float = 0.02
    /// A winning sentence must clear this cosine before its paragraph is
    /// admitted to the sentence arm. Without it, one incidental sentence can
    /// carry a long parent into the results.
    private static let sentenceFloor: Float = 0.35

    /// Arm weights.
    ///
    /// `.quote` is measured: a sweep over 400 known-item queries converged here
    /// (nDCG@10 0.852, against 0.747 for the original 0.8/1.0/1.6 prior). `para`
    /// is low because that arm is genuinely the weakest, per the table above.
    ///
    /// `.journal` remains a reasoned prior. The synthetic query set is
    /// keyword-shaped, so it cannot validate journal weights -- a journal entry
    /// is long, first-person, and shares little vocabulary with the writings,
    /// which is why the lexical arm is damped here.
    struct Weights {
        let paragraph: Float
        let sentence: Float
        let lexical: Float

        static let quote = Weights(paragraph: 0.4, sentence: 1.3, lexical: 1.6)
        static let journal = Weights(paragraph: 0.7, sentence: 1.3, lexical: 0.4)

        static func forMode(_ mode: SearchMode) -> Weights {
            switch mode {
            case .quote: return .quote
            case .journal: return .journal
            }
        }
    }

    private let database: CorpusDatabase
    private let paragraphVectors: VectorMatrix
    private let sentenceVectors: VectorMatrix
    private let normalizer = TextNormalizer()

    /// Paragraphs excluded from the vector arms (citation and endnote blobs).
    private let apparatusMask: [Bool]
    /// `author_ord` per paragraph row, for the author pre-filter.
    private let authorOrdinals: [Int32]
    private let authorOrdinalByName: [String: Int32]
    /// Parent paragraph row per sentence row.
    private let sentenceParents: [Int32]

    /// Score buffers, allocated once. A query makes no allocations in the hot
    /// path: 20,846 + 97,878 floats is ~475 KB held for the process lifetime.
    private let paragraphScoreBuffer: ScoreBuffer
    private let sentenceScoreBuffer: ScoreBuffer
    private var paragraphScores: UnsafeMutableBufferPointer<Float> {
        paragraphScoreBuffer.storage
    }
    private var sentenceScores: UnsafeMutableBufferPointer<Float> {
        sentenceScoreBuffer.storage
    }

    public let corpusVersion: String
    public let modelName: String
    /// Instruction prefix this model expects on queries. Empty for models that
    /// do not use one. Applied to queries ONLY -- never to passages.
    public let queryPrefix: String
    public let paragraphCount: Int
    public let sentenceCount: Int

    // MARK: - Lifecycle

    public init(bundle: Bundle = .main, expectedDimension: Int = 384) throws {
        func resource(_ name: String, _ ext: String) throws -> URL {
            guard let url = bundle.url(forResource: name, withExtension: ext) else {
                throw CorpusError.resourceMissing("\(name).\(ext)")
            }
            return url
        }

        // Everything is computed into locals and assigned to `self` at the end.
        // An actor's non-async `init` is nonisolated, so Swift 6 permits writing
        // a stored property but not reading one back -- `self.paragraphCount`
        // after assigning it is an error, not a convenience.
        let database = try CorpusDatabase(url: try resource("corpus", "sqlite3"))
        let metadata = try database.metadata()

        // The fold that built the FTS index must be the fold that folds queries,
        // or lexical matching silently degrades instead of failing.
        if let stored = metadata["normalizer_version"], let version = Int(stored),
           version != TextNormalizer.version {
            throw CorpusError.metadataMismatch(
                "corpus was built with normalizer v\(version), app has "
                    + "v\(TextNormalizer.version)"
            )
        }
        if let stored = metadata["embed_dim"], let dimension = Int(stored),
           dimension != expectedDimension {
            throw CorpusError.metadataMismatch(
                "corpus embed_dim \(dimension) != app \(expectedDimension)"
            )
        }

        let paragraphVectors = try VectorMatrix(
            url: try resource("corpus", "paravec"), expectedDimension: expectedDimension
        )
        let sentenceVectors = try VectorMatrix(
            url: try resource("corpus", "sentvec"), expectedDimension: expectedDimension
        )
        let paragraphCount = paragraphVectors.count
        let sentenceCount = sentenceVectors.count

        // rowid is 1..N contiguous by construction, so the arrays below line up
        // with the vector matrices by index. build_corpus.py asserts that
        // invariant at build time; this checks the two artifacts agree, which is
        // what would break if a stale vector file shipped with a newer database.
        let declaredParagraphs = Int(metadata["paragraph_count"] ?? "") ?? paragraphCount
        let declaredSentences = Int(metadata["sentence_count"] ?? "") ?? sentenceCount
        guard declaredParagraphs == paragraphCount, declaredSentences == sentenceCount
        else {
            throw CorpusError.metadataMismatch(
                "database declares \(declaredParagraphs)/\(declaredSentences) but "
                    + "vector files hold \(paragraphCount)/\(sentenceCount)"
            )
        }

        self.database = database
        self.corpusVersion = metadata["corpus_version"] ?? "unknown"
        self.modelName = metadata["model_name"] ?? "unknown"
        self.queryPrefix = metadata["query_prefix"] ?? ""
        self.paragraphVectors = paragraphVectors
        self.sentenceVectors = sentenceVectors
        self.paragraphCount = paragraphCount
        self.sentenceCount = sentenceCount
        self.apparatusMask = try database.apparatusMask(count: paragraphCount)
        self.authorOrdinals = try database.authorOrdinals(count: paragraphCount)
        self.authorOrdinalByName = try database.authorOrdinalMap()
        self.sentenceParents = try database.sentenceParents(count: sentenceCount)
        self.paragraphScoreBuffer = ScoreBuffer(count: paragraphCount)
        self.sentenceScoreBuffer = ScoreBuffer(count: sentenceCount)
    }

    /// Page in the vector files while the Core ML model loads, so the first
    /// search does not pay for ~53 MB of demand paging.
    public func warmUp() {
        paragraphVectors.prefetch()
        sentenceVectors.prefetch()
    }

    // MARK: - Search

    public func search(
        query: String,
        queryVector: [Float],
        mode: SearchMode,
        limit: Int,
        authorFilter: Set<Author>? = nil
    ) throws -> [ParagraphResult] {
        let weights = Weights.forMode(mode)

        // Build the exclusion mask once: apparatus always, plus authors the user
        // filtered out. This is a PRE-filter. Post-filtering a top-200 would
        // return fewer than `limit` results whenever a filter is active.
        let excluded = exclusionMask(authorFilter: authorFilter)

        let paragraphRanking = scoreParagraphs(queryVector: queryVector, excluded: excluded)
        let (sentenceRanking, bestSentence) = scoreSentences(
            queryVector: queryVector, excluded: excluded
        )
        let lexicalRanking = try scoreLexical(query: query, authorFilter: authorFilter)

        var fused: [Int: Float] = [:]
        fused.reserveCapacity(Self.candidatesPerArm * 3)
        accumulate(paragraphRanking, weight: weights.paragraph, into: &fused)
        accumulate(sentenceRanking, weight: weights.sentence, into: &fused)
        accumulate(lexicalRanking, weight: weights.lexical, into: &fused)

        if mode == .quote {
            let phrase = normalizer.phraseExpression(query)
            if !phrase.isEmpty {
                for row in database.phraseMatches(phraseExpression: phrase, limit: 50)
                where fused[row] != nil {
                    fused[row, default: 0] += Self.phraseBonus
                }
            }
        }

        // Tie-break on paragraph cosine then row, so ordering is stable across
        // identical queries rather than depending on dictionary iteration.
        let ordered = fused.sorted { lhs, rhs in
            if lhs.value != rhs.value { return lhs.value > rhs.value }
            let leftCosine = paragraphScores[lhs.key]
            let rightCosine = paragraphScores[rhs.key]
            if leftCosine != rightCosine { return leftCosine > rightCosine }
            return lhs.key < rhs.key
        }

        return try ordered.prefix(limit).compactMap { entry in
            try hydrate(row: entry.key, score: entry.value, bestSentence: bestSentence[entry.key])
        }
    }

    // MARK: - Arms

    private func scoreParagraphs(queryVector: [Float], excluded: [Bool]?) -> [Int] {
        paragraphVectors.score(query: queryVector, into: paragraphScores)
        var heap = TopK(capacity: Self.candidatesPerArm)
        heap.insert(
            scores: UnsafeBufferPointer(paragraphScores),
            count: paragraphCount,
            excluded: excluded
        )
        return heap.rankedIndices()
    }

    /// Score sentences, then max-pool onto parent paragraphs.
    ///
    /// Max rather than mean: a paragraph addressing several themes should be
    /// retrievable by its best-matching sentence, which is the whole point of
    /// the sentence index. Averaging would reintroduce the dilution the
    /// paragraph arm already suffers from.
    private func scoreSentences(
        queryVector: [Float], excluded: [Bool]?
    ) -> (ranking: [Int], best: [Int: (sentenceRow: Int, score: Float)]) {
        sentenceVectors.score(query: queryVector, into: sentenceScores)

        var heap = TopK(capacity: Self.sentenceCandidates)
        heap.insert(scores: UnsafeBufferPointer(sentenceScores), count: sentenceCount)

        var best: [Int: (sentenceRow: Int, score: Float)] = [:]
        best.reserveCapacity(Self.sentenceCandidates)
        for candidate in heap.ranked() {
            guard candidate.score >= Self.sentenceFloor else { continue }
            let parent = Int(sentenceParents[candidate.index])
            guard parent >= 0, parent < paragraphCount else { continue }
            if let excluded, excluded[parent] { continue }
            if let existing = best[parent], existing.score >= candidate.score { continue }
            best[parent] = (sentenceRow: candidate.index, score: candidate.score)
        }

        let ranking = best
            .sorted { $0.value.score > $1.value.score }
            .prefix(Self.candidatesPerArm)
            .map(\.key)
        return (ranking, best)
    }

    private func scoreLexical(query: String, authorFilter: Set<Author>?) throws -> [Int] {
        let expression = normalizer.matchExpression(query)
        guard !expression.isEmpty else { return [] }
        let ordinals = authorFilter.map { filter in
            filter.compactMap { authorOrdinalByName[$0.rawValue] }
        }
        return try database.bm25Search(
            matchExpression: expression,
            limit: Self.candidatesPerArm,
            authorOrdinals: ordinals
        )
    }

    private func accumulate(_ ranking: [Int], weight: Float, into fused: inout [Int: Float]) {
        guard weight > 0 else { return }
        for (offset, row) in ranking.enumerated() {
            fused[row, default: 0] += weight / (Self.rrfK + Float(offset + 1))
        }
    }

    // MARK: - Filtering

    private func exclusionMask(authorFilter: Set<Author>?) -> [Bool]? {
        guard let authorFilter, !authorFilter.isEmpty else {
            return apparatusMask.contains(true) ? apparatusMask : nil
        }
        let allowed = Set(authorFilter.compactMap { authorOrdinalByName[$0.rawValue] })
        var mask = apparatusMask
        for row in 0..<paragraphCount where !allowed.contains(authorOrdinals[row]) {
            mask[row] = true
        }
        return mask
    }

    // MARK: - Hydration

    private func hydrate(
        row: Int,
        score: Float,
        bestSentence: (sentenceRow: Int, score: Float)?
    ) throws -> ParagraphResult? {
        guard let paragraph = try database.paragraph(rowid: row + 1) else { return nil }

        var highlight: Range<Int>?
        if let bestSentence,
           let range = try database.sentenceRange(sentenceRowid: bestSentence.sentenceRow + 1) {
            highlight = range.start..<(range.start + range.length)
        }

        return ParagraphResult(
            id: paragraph.documentId,
            text: paragraph.text,
            sourceFile: paragraph.workId,
            paragraphId: paragraph.orderStart,
            author: Author(rawValue: paragraph.author) ?? .other,
            score: score,
            workPath: paragraph.workPath,
            sectionNum: paragraph.sectionNum,
            anchorId: paragraph.anchorId,
            workTitle: paragraph.workTitle,
            highlightRange: highlight
        )
    }

    // MARK: - Diagnostics

    /// One arm's ranking, for the parity harness and the Settings diagnostics.
    public struct ArmRanking: Sendable {
        public let name: String
        public let rows: [Int]
        public let scores: [Float]
    }

    /// Per-arm rankings for a query, before fusion.
    ///
    /// Exposed because a fused list cannot tell you *which* arm found a result,
    /// and that is the first thing worth knowing when a query returns something
    /// surprising. Also what the parity harness compares against the numpy
    /// oracle, arm by arm, so a discrepancy localises immediately instead of
    /// showing up as "fused output differs".
    public func debugArms(
        query: String,
        queryVector: [Float],
        limit: Int
    ) throws -> [ArmRanking] {
        let excluded = exclusionMask(authorFilter: nil)

        let paragraphRows = scoreParagraphs(queryVector: queryVector, excluded: excluded)
        let paragraphArm = ArmRanking(
            name: "para",
            rows: Array(paragraphRows.prefix(limit)),
            scores: paragraphRows.prefix(limit).map { paragraphScores[$0] }
        )

        let (sentenceRows, best) = scoreSentences(queryVector: queryVector, excluded: excluded)
        let sentenceArm = ArmRanking(
            name: "sent",
            rows: Array(sentenceRows.prefix(limit)),
            scores: sentenceRows.prefix(limit).map { best[$0]?.score ?? 0 }
        )

        let lexicalRows = try scoreLexical(query: query, authorFilter: nil)
        let lexicalArm = ArmRanking(
            name: "lex",
            rows: Array(lexicalRows.prefix(limit)),
            // BM25 scores are not retained: the arm contributes rank only.
            scores: []
        )

        return [paragraphArm, sentenceArm, lexicalArm]
    }

    // MARK: - Migration support

    /// Look up a paragraph by its current document id, or nil if there is none.
    ///
    /// Used by `CorpusMigrator` to tell "this save already points at a live
    /// paragraph" from "this save needs relinking", which is what makes the
    /// migration idempotent.
    public func paragraph(documentId: String) throws -> ParagraphRow? {
        try database.paragraph(documentId: documentId)
    }

    /// Resolve a previously shipped document id through the migration map.
    public func migratedDocumentId(
        from oldId: String
    ) throws -> MigrationLookup {
        try database.migratedDocumentId(from: oldId)
    }

    /// Document id for a vector row, so the harness can compare across
    /// implementations without depending on row numbering.
    public func documentId(forRow row: Int) throws -> String? {
        try database.paragraph(rowid: row + 1)?.documentId
    }

    // MARK: - Stats

    public func stats() throws -> CorpusStats {
        var byAuthor: [Author: Int] = [:]
        for (name, count) in try database.countByAuthor() {
            byAuthor[Author(rawValue: name) ?? .other, default: 0] += count
        }
        return CorpusStats(
            corpusVersion: corpusVersion,
            modelName: modelName,
            paragraphCount: paragraphCount,
            sentenceCount: sentenceCount,
            paragraphsByAuthor: byAuthor
        )
    }
}

/// Summary of the loaded corpus, for the Settings screen.
public struct CorpusStats: Sendable {
    public let corpusVersion: String
    public let modelName: String
    public let paragraphCount: Int
    public let sentenceCount: Int
    public let paragraphsByAuthor: [Author: Int]
}
