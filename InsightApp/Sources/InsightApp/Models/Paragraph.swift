import Foundation

// The `@Model Paragraph` class that used to live here has been removed. It was
// in no `Schema`, was never instantiated, and still carried a `vectorId: UInt64?`
// field documented as "the embedding vector ID in ObjectBox" -- a leftover from
// an abandoned storage design. Corpus paragraphs now live in the read-only
// `corpus.sqlite3` artifact, so there is nothing for a SwiftData model to hold;
// `SavedParagraph` remains the only persisted model.
//
// Dropping it also drops this file's SwiftData import, which lets the retrieval
// path be compiled on its own by the parity harness.

/// Lightweight struct for search results without SwiftData dependency
public struct ParagraphResult: Identifiable, Sendable {
    public let id: String
    public let text: String
    public let sourceFile: String
    public let paragraphId: Int
    public let author: Author
    public let score: Float

    /// Path relative to /library/ for URL construction
    public let workPath: String?

    /// Section number for multi-section works
    public let sectionNum: Int?

    /// Anchor ID for paragraph deep linking
    public let anchorId: String?

    /// Human-readable work title
    public let workTitle: String?

    /// UTF-16 range of the sentence that matched best, within `text`.
    ///
    /// Produced by the sentence arm, which knows *which* sentence earned the
    /// hit, so the UI can point at it instead of making the reader scan a
    /// 200-word passage. UTF-16 because that is what `String.Index(utf16Offset:)`
    /// and `AttributedString` want, and because the offsets are computed in
    /// UTF-16 code units by the corpus build.
    ///
    /// `nil` when the result came only from the paragraph or lexical arm.
    public let highlightRange: Range<Int>?

    public init(
        id: String,
        text: String,
        sourceFile: String,
        paragraphId: Int,
        author: Author,
        score: Float,
        workPath: String? = nil,
        sectionNum: Int? = nil,
        anchorId: String? = nil,
        workTitle: String? = nil,
        highlightRange: Range<Int>? = nil
    ) {
        self.id = id
        self.text = text
        self.sourceFile = sourceFile
        self.paragraphId = paragraphId
        self.author = author
        self.score = score
        self.workPath = workPath
        self.sectionNum = sectionNum
        self.anchorId = anchorId
        self.workTitle = workTitle
        self.highlightRange = highlightRange
    }

    /// `highlightRange` resolved against `text`, or nil if there is no highlight
    /// or the range does not fit the text.
    ///
    /// Bounds are re-checked rather than trusted: a stale offset would otherwise
    /// trap at runtime, and the corpus and the app version can disagree.
    ///
    /// The UI styles this range directly instead of searching `text` for the
    /// matched sentence -- a sentence that appears twice in a paragraph would
    /// otherwise have its first copy styled rather than the one that matched.
    public var highlightedStringRange: Range<String.Index>? {
        guard let highlightRange else { return nil }
        let utf16 = text.utf16
        guard highlightRange.lowerBound >= 0,
              highlightRange.lowerBound <= highlightRange.upperBound,
              highlightRange.upperBound <= utf16.count,
              let start = String.Index(
                  utf16.index(utf16.startIndex, offsetBy: highlightRange.lowerBound),
                  within: text
              ),
              let end = String.Index(
                  utf16.index(utf16.startIndex, offsetBy: highlightRange.upperBound),
                  within: text
              )
        else { return nil }
        return start..<end
    }

    /// The matched sentence, or nil if there is no highlight or the range does
    /// not fit the text.
    public var highlightedSentence: String? {
        guard let range = highlightedStringRange else { return nil }
        return String(text[range])
    }

    /// URL to the specific paragraph on bahai.org
    public var libraryURL: URL? {
        // Use new deep linking if available
        if let workPath = workPath {
            var urlString = "https://www.bahai.org/library/\(workPath)"
            if let sectionNum = sectionNum {
                urlString += "/\(sectionNum)"
            }
            if let anchorId = anchorId {
                urlString += "#\(anchorId)"
            }
            return URL(string: urlString)
        }
        // Fall back to old mapper for legacy data
        return BahaiLibraryURLMapper.url(for: sourceFile)
    }
}
