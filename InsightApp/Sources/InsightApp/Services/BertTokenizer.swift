import Foundation

/// BERT WordPiece tokenizer for use with sentence transformer models
public final class BertTokenizer: Sendable {
    private let vocab: [String: Int32]
    private let idToToken: [Int32: String]
    private let maxLength: Int

    // Special tokens
    private let clsToken = "[CLS]"
    private let sepToken = "[SEP]"
    private let padToken = "[PAD]"
    private let unkToken = "[UNK]"

    private let clsId: Int32
    private let sepId: Int32
    private let padId: Int32
    private let unkId: Int32

    /// Initialize tokenizer with vocabulary file
    /// - Parameters:
    ///   - vocabURL: URL to vocab.txt file
    ///   - maxLength: Maximum sequence length (default: 128)
    public init(vocabURL: URL, maxLength: Int = 128) throws {
        let content = try String(contentsOf: vocabURL, encoding: .utf8)
        let lines = content.components(separatedBy: .newlines)

        var vocab: [String: Int32] = [:]
        var idToToken: [Int32: String] = [:]

        for (index, line) in lines.enumerated() {
            guard !line.isEmpty else { continue }
            let id = Int32(index)
            vocab[line] = id
            idToToken[id] = line
        }

        self.vocab = vocab
        self.idToToken = idToToken
        self.maxLength = maxLength

        // Get special token IDs
        guard let clsId = vocab[clsToken],
              let sepId = vocab[sepToken],
              let padId = vocab[padToken],
              let unkId = vocab[unkToken] else {
            throw TokenizerError.missingSpecialTokens
        }

        self.clsId = clsId
        self.sepId = sepId
        self.padId = padId
        self.unkId = unkId
    }

    /// Initialize tokenizer from app bundle
    /// - Parameter maxLength: Maximum sequence length (default: 128)
    public convenience init(maxLength: Int = 128) throws {
        guard let url = Bundle.main.url(forResource: "vocab", withExtension: "txt") else {
            throw TokenizerError.vocabNotFound
        }
        try self.init(vocabURL: url, maxLength: maxLength)
    }

    /// Tokenize text and return input IDs and attention mask
    /// - Parameter text: Text to tokenize
    /// - Returns: Tuple of (inputIds, attentionMask) as Int32 arrays
    public func encode(_ text: String) -> (inputIds: [Int32], attentionMask: [Int32]) {
        // Tokenize using WordPiece
        let tokens = tokenize(text)

        // Convert to IDs with [CLS] and [SEP]
        var inputIds: [Int32] = [clsId]

        // Add token IDs (leaving room for [CLS] and [SEP])
        let maxTokens = maxLength - 2
        for token in tokens.prefix(maxTokens) {
            inputIds.append(vocab[token] ?? unkId)
        }

        inputIds.append(sepId)

        // Create attention mask (1 for real tokens, 0 for padding)
        var attentionMask = [Int32](repeating: 1, count: inputIds.count)

        // Pad to maxLength
        while inputIds.count < maxLength {
            inputIds.append(padId)
            attentionMask.append(0)
        }

        return (inputIds, attentionMask)
    }

    /// Tokenize text using WordPiece algorithm
    private func tokenize(_ text: String) -> [String] {
        var tokens: [String] = []

        // Basic preprocessing: lowercase, strip accents, split on
        // whitespace/punctuation.
        let normalized = Self.stripAccents(text.lowercased())
        let words = splitOnWhitespaceAndPunctuation(normalized)

        for word in words {
            let wordTokens = wordPieceTokenize(word)
            tokens.append(contentsOf: wordTokens)
        }

        return tokens
    }

    /// Strip accents, matching HuggingFace `BasicTokenizer._run_strip_accents`.
    ///
    /// This is required for correctness, not cosmetics. `bert-base-uncased`-family
    /// tokenizers (including bge-small's) have `do_lower_case=True` with
    /// `strip_accents` unset, which in HuggingFace means accents ARE stripped. So
    /// the corpus was embedded from accent-stripped tokens:
    ///
    ///     "Bahá'u'lláh" -> ["baha", "'", "u", "'", "ll", "##ah"]
    ///     "Baha'u'llah" -> ["baha", "'", "u", "'", "ll", "##ah"]   (identical)
    ///     "Ḥusayn"      -> ["hu", "##say", "##n"]
    ///
    /// Without this step a query typed with diacritics tokenises differently from
    /// the passages it should match, and the resulting vector lands in a slightly
    /// wrong place -- a silent quality loss with no error anywhere. This corpus is
    /// dense with transliterated Persian and Arabic, so it is the common case
    /// rather than an edge case.
    ///
    /// HuggingFace's rule is: NFD normalise, then drop every character of Unicode
    /// category `Mn` (nonspacing mark). `generalCategory == .nonspacingMark` is
    /// exactly that category, so this matches character-for-character rather than
    /// approximately.
    ///
    /// Note this is deliberately NOT `TextNormalizer.fold`. The fold additionally
    /// deletes apostrophes and hyphens, which is right for the FTS index and wrong
    /// here: HuggingFace keeps them as separate tokens, as the example above shows.
    /// Two normalisations with two different jobs.
    static func stripAccents(_ text: String) -> String {
        var scalars = String.UnicodeScalarView()
        scalars.reserveCapacity(text.unicodeScalars.count)
        for scalar in text.decomposedStringWithCanonicalMapping.unicodeScalars
        where scalar.properties.generalCategory != .nonspacingMark {
            scalars.append(scalar)
        }
        return String(scalars)
    }

    /// Split text on whitespace and punctuation, keeping punctuation as separate tokens
    private func splitOnWhitespaceAndPunctuation(_ text: String) -> [String] {
        var words: [String] = []
        var currentWord = ""

        for char in text {
            if char.isWhitespace {
                if !currentWord.isEmpty {
                    words.append(currentWord)
                    currentWord = ""
                }
            } else if char.isPunctuation || char.isSymbol {
                if !currentWord.isEmpty {
                    words.append(currentWord)
                    currentWord = ""
                }
                words.append(String(char))
            } else {
                currentWord.append(char)
            }
        }

        if !currentWord.isEmpty {
            words.append(currentWord)
        }

        return words
    }

    /// Longest word WordPiece will attempt, matching HuggingFace's
    /// `WordpieceTokenizer(max_input_chars_per_word=100)`.
    ///
    /// Load-bearing for more than parity. The loop below is quadratic in the
    /// word length and allocates a fresh `String` per candidate substring, so
    /// cost grows as the cube of the input *bytes*. Queries are user text and
    /// `.journal` mode invites pasting a whole entry, so a single long run
    /// without whitespace -- a URL, a base64 blob, a CJK passage, or a leaned-on
    /// key -- reaches this with no bound. At a few thousand characters that is
    /// already seconds of work per keystroke on the search path.
    ///
    /// HuggingFace emits a single [UNK] for anything longer, so clamping here
    /// is what the corpus was embedded against as well as what keeps search
    /// responsive.
    private static let maxCharactersPerWord = 100

    /// Apply WordPiece tokenization to a single word
    private func wordPieceTokenize(_ word: String) -> [String] {
        guard !word.isEmpty else { return [] }

        // Check if entire word is in vocab
        if vocab[word] != nil {
            return [word]
        }

        guard word.count <= Self.maxCharactersPerWord else {
            return [unkToken]
        }

        var tokens: [String] = []
        var start = word.startIndex

        while start < word.endIndex {
            var end = word.endIndex
            var found = false

            while start < end {
                let substring = String(word[start..<end])
                let candidate = start == word.startIndex ? substring : "##\(substring)"

                if vocab[candidate] != nil {
                    tokens.append(candidate)
                    found = true
                    break
                }

                // Try shorter substring
                end = word.index(before: end)
            }

            if !found {
                // Character not in vocab, use [UNK]
                tokens.append(unkToken)
                start = word.index(after: start)
            } else {
                start = end
            }
        }

        return tokens
    }
}

/// Tokenizer errors
public enum TokenizerError: Error, LocalizedError {
    case vocabNotFound
    case missingSpecialTokens

    public var errorDescription: String? {
        switch self {
        case .vocabNotFound:
            return "Could not find vocab.txt in app bundle"
        case .missingSpecialTokens:
            return "Vocabulary is missing required special tokens ([CLS], [SEP], [PAD], [UNK])"
        }
    }
}
