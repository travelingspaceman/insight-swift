import Foundation
import SwiftData

/// Represents a paragraph saved to the user's personal library
@Model
public final class SavedParagraph {
    /// Unique identifier (matches the paragraph's documentId)
    public var documentId: String = ""

    /// The full text content of the paragraph
    public var text: String = ""

    /// The source filename
    public var sourceFile: String = ""

    /// The original paragraph number in the document
    public var paragraphId: Int = 0

    /// The author category
    public var authorRaw: String = ""

    /// When this paragraph was saved
    public var savedDate: Date = Date()
    
    /// Optional user notes about this paragraph
    public var notes: String?
    
    /// Metadata for constructing library URLs
    public var workPath: String?
    public var sectionNum: Int?
    public var anchorId: String?
    public var workTitle: String?

    /// True when this save's source paragraph no longer exists in the corpus.
    ///
    /// Set by `CorpusMigrator` when a saved `documentId` cannot be relinked --
    /// usually because the passage was website chrome that is now filtered out.
    /// Orphans are never deleted: this model is fully denormalised, so the text
    /// and the user's notes are still intact and worth keeping. The flag just
    /// lets the library mark them, instead of silently showing a paragraph whose
    /// "Read Online" link may no longer resolve.
    ///
    /// Defaulted, which is what makes it a CloudKit-legal lightweight addition.
    public var isOrphaned: Bool = false

    /// Computed property for author enum
    public var author: Author {
        get { Author(rawValue: authorRaw) ?? .other }
        set { authorRaw = newValue.rawValue }
    }
    
    public init(
        documentId: String,
        text: String,
        sourceFile: String,
        paragraphId: Int,
        author: Author,
        savedDate: Date = Date(),
        notes: String? = nil,
        workPath: String? = nil,
        sectionNum: Int? = nil,
        anchorId: String? = nil,
        workTitle: String? = nil
    ) {
        self.documentId = documentId
        self.text = text
        self.sourceFile = sourceFile
        self.paragraphId = paragraphId
        self.authorRaw = author.rawValue
        self.savedDate = savedDate
        self.notes = notes
        self.workPath = workPath
        self.sectionNum = sectionNum
        self.anchorId = anchorId
        self.workTitle = workTitle
    }
    
    /// Create a SavedParagraph from a ParagraphResult
    public convenience init(from result: ParagraphResult, notes: String? = nil) {
        self.init(
            documentId: result.id,
            text: result.text,
            sourceFile: result.sourceFile,
            paragraphId: result.paragraphId,
            author: result.author,
            savedDate: Date(),
            notes: notes,
            workPath: result.workPath,
            sectionNum: result.sectionNum,
            anchorId: result.anchorId,
            workTitle: result.workTitle
        )
    }
    
    /// URL to the specific paragraph on bahai.org
    public var libraryURL: URL? {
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
        return BahaiLibraryURLMapper.url(for: sourceFile)
    }
}
