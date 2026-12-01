import Foundation
import SwiftData

/// In-memory set of saved `documentId`s, so a result row can answer "am I
/// saved?" without touching the database.
///
/// Replaces the previous approach, where each `SearchResultRow` ran its own
/// `FetchDescriptor<SavedParagraph>()` with no predicate in `.task`, filtered
/// the whole array in Swift, and did the same again on save and unsave. With ten
/// results on screen that was ten or more full table scans per search, all on
/// the main actor. The comments there said it was done "to avoid predicate
/// issues".
///
/// A `Set<String>` is the right shape for this: membership is the only question
/// asked, the library is small, and keeping it in memory means the answer is
/// available synchronously during view updates.
@MainActor
@Observable
public final class SavedIndex {
    private let container: ModelContainer
    private var savedIds: Set<String> = []

    public init(container: ModelContainer) {
        self.container = container
        reload()
    }

    /// Re-read the set from the store.
    ///
    /// Called at init and after CloudKit merges. Cheap enough to be unremarkable
    /// at library sizes, and this is the only full fetch in the class.
    public func reload() {
        let context = ModelContext(container)
        var descriptor = FetchDescriptor<SavedParagraph>()
        // Only the id is needed for membership.
        descriptor.propertiesToFetch = [\.documentId]
        do {
            savedIds = Set(try context.fetch(descriptor).map(\.documentId))
        } catch {
            print("⚠️ could not load saved paragraph ids: \(error)")
            savedIds = []
        }
    }

    public func isSaved(_ documentId: String) -> Bool {
        savedIds.contains(documentId)
    }

    public var count: Int { savedIds.count }

    /// Save a search result, unless it is already saved.
    ///
    /// The membership check matters: CloudKit forbids `@Attribute(.unique)`, so
    /// nothing at the storage layer prevents a duplicate row.
    public func save(_ result: ParagraphResult, notes: String? = nil) {
        guard !savedIds.contains(result.id) else { return }
        let context = ModelContext(container)
        context.insert(SavedParagraph(from: result, notes: notes))
        do {
            try context.save()
            savedIds.insert(result.id)
        } catch {
            print("⚠️ could not save paragraph \(result.id): \(error)")
        }
    }

    /// Remove every saved row with this `documentId`.
    ///
    /// Plural by design: duplicates can pre-date this class, so unsaving must
    /// clear them all or the bookmark would appear to come back.
    public func remove(documentId: String) {
        let context = ModelContext(container)
        let descriptor = FetchDescriptor<SavedParagraph>(
            predicate: #Predicate { $0.documentId == documentId }
        )
        do {
            for row in try context.fetch(descriptor) {
                context.delete(row)
            }
            try context.save()
            savedIds.remove(documentId)
        } catch {
            print("⚠️ could not remove paragraph \(documentId): \(error)")
        }
    }

    public func toggle(_ result: ParagraphResult) {
        if savedIds.contains(result.id) {
            remove(documentId: result.id)
        } else {
            save(result)
        }
    }
}
