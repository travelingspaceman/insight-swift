import Foundation

/// Main-actor facade over the retrieval stack, for SwiftUI to observe.
///
/// Holds no search state of its own: it owns the `EmbeddingService` actor and
/// the `HybridSearchIndex` actor and awaits into them. The observable flags
/// exist so views can show progress; the work happens off the main actor.
///
/// This replaces the previous implementation, which was `@MainActor` *and* did
/// the searching: it fetched all 22,133 SwiftData rows with no predicate and ran
/// a scalar cosine loop on the main thread, re-materialising each vector from
/// `Data` and recomputing the query norm once per row.
@MainActor
public final class SemanticSearchEngine: ObservableObject {
    private let embeddingService: EmbeddingService

    /// The loaded corpus index, or nil before `prepare()` succeeds.
    ///
    /// Exposed read-only so `CorpusMigrator` can reuse the already-open corpus
    /// at launch rather than mapping the vector files and opening SQLite a
    /// second time.
    public private(set) var index: HybridSearchIndex?

    @Published public private(set) var isReady = false
    @Published public private(set) var isSearching = false
    @Published public private(set) var error: Error?

    /// Corpus and model identity, for the Settings screen.
    @Published public private(set) var corpusVersion: String = "—"
    @Published public private(set) var modelName: String = "—"

    /// Instruction prefix the corpus's model expects on queries. Read from the
    /// corpus rather than hardcoded, so swapping models is a rebuild and not a
    /// code change.
    private var queryPrefix: String = ""

    public init() {
        self.embeddingService = EmbeddingService()
    }

    /// Load the Core ML model and open the corpus.
    ///
    /// The two are independent, so they run concurrently: the model load is the
    /// slow part, and `warmUp()` pages in ~53 MB of mapped vectors meanwhile.
    public func prepare() async {
        do {
            async let modelReady: Void = embeddingService.prepare()
            let index = try HybridSearchIndex()
            try await modelReady

            // A corpus built with a different model than the app embeds queries
            // with produces plausible but wrong results, so check rather than
            // assume. This is the one mismatch that is otherwise invisible.
            let indexModel = index.modelName
            self.index = index
            self.corpusVersion = index.corpusVersion
            self.modelName = indexModel
            self.queryPrefix = index.queryPrefix

            await index.warmUp()
            self.isReady = await embeddingService.ready
            self.error = nil
        } catch {
            self.error = error
            self.isReady = false
        }
    }

    /// Run a hybrid search.
    public func search(
        query: String,
        mode: SearchMode = .quote,
        limit: Int = 10,
        authorFilter: Set<Author>? = nil
    ) async throws -> [ParagraphResult] {
        guard isReady, let index else {
            throw EmbeddingError.modelNotReady
        }

        isSearching = true
        defer { isSearching = false }

        // The prefix belongs to the query only; passages were embedded without it.
        let queryVector = try await embeddingService.generateQueryEmbedding(
            for: query, instructionPrefix: queryPrefix
        )

        return try await index.search(
            query: query,
            queryVector: queryVector,
            mode: mode,
            limit: limit,
            authorFilter: authorFilter
        )
    }

    /// Per-arm rankings for a query, for the Settings diagnostics view.
    ///
    /// A fused list cannot say which arm found a result, which is the first
    /// thing worth knowing when a query returns something surprising.
    public func debugArms(
        query: String,
        limit: Int = 10
    ) async throws -> [HybridSearchIndex.ArmRanking] {
        guard isReady, let index else { throw EmbeddingError.modelNotReady }
        let queryVector = try await embeddingService.generateQueryEmbedding(
            for: query, instructionPrefix: queryPrefix
        )
        return try await index.debugArms(query: query, queryVector: queryVector, limit: limit)
    }

    public func stats() async throws -> CorpusStats {
        guard let index else { throw EmbeddingError.modelNotReady }
        return try await index.stats()
    }
}
