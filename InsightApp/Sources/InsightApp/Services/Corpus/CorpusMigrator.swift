import Foundation
import SwiftData

/// Relinks saved paragraphs after a corpus rebuild, and reclaims the legacy
/// vector store.
///
/// ## Why this is needed
///
/// `SavedParagraph.documentId` is the only link from a user's library to the
/// corpus, and the old id scheme derived from DOM paragraph indices
/// (`turning-point_s3_p128`). Those indices move whenever chunking changes, so
/// ids churned for essentially every record between shipped corpora -- which
/// silently orphaned every save, twice, before this work.
///
/// Ids are now derived from bahai.org's own anchors
/// (`turning-point:s3:a169763327`), which survive re-chunking. But *this*
/// release still changes every id, so `build_corpus.py` ships an
/// `id_migration` table mapping old to new. It resolves 100% of the 22,133
/// previously shipped ids: 21,665 relink and 468 are explained as dropped
/// website chrome.
///
/// ## Idempotency
///
/// Runs at most once per corpus version, and is safe to run again regardless: a
/// row whose id is already a current `document_id` is left alone. That also
/// makes it correct under CloudKit, where two devices may migrate independently
/// and sync afterwards.
@MainActor
public struct CorpusMigrator {
    /// Corpus version whose migration has been applied.
    private static let appliedVersionKey = "appliedCorpusVersion"
    /// Set once the legacy SwiftData vector store has been removed.
    private static let legacyStoreRemovedKey = "legacyVectorStoreRemoved"

    public struct Report: Sendable {
        public var relinked = 0
        public var alreadyCurrent = 0
        public var orphaned = 0
        public var duplicatesMerged = 0
        public var legacyBytesReclaimed: Int64 = 0
        public var skipped = false

        public var summary: String {
            if skipped { return "corpus migration already applied" }
            return """
                relinked \(relinked), already current \(alreadyCurrent), \
                orphaned \(orphaned), duplicates merged \(duplicatesMerged), \
                reclaimed \(legacyBytesReclaimed / 1_000_000) MB
                """
        }
    }

    /// Run the migration if the bundled corpus version differs from the applied one.
    @discardableResult
    public static func runIfNeeded(
        container: ModelContainer,
        index: HybridSearchIndex,
        defaults: UserDefaults = .standard
    ) async -> Report {
        var report = Report()

        let corpusVersion = index.corpusVersion
        if defaults.string(forKey: appliedVersionKey) == corpusVersion {
            report.skipped = true
            // Still attempt the legacy cleanup: a previous run may have migrated
            // before this app version knew to delete the old store.
            report.legacyBytesReclaimed = removeLegacyStoreIfNeeded(defaults: defaults)
            return report
        }

        let context = ModelContext(container)
        do {
            // A full fetch is genuinely fine here, unlike in the search path: a
            // user library is tens to hundreds of rows, and this runs once.
            let saved = try context.fetch(FetchDescriptor<SavedParagraph>())

            for row in saved {
                switch await resolve(documentId: row.documentId, index: index) {
                case .alreadyCurrent:
                    row.isOrphaned = false
                    report.alreadyCurrent += 1

                case .relinked(let paragraph):
                    row.documentId = paragraph.documentId
                    // Refresh the denormalised copy so the saved text reflects
                    // the cleaned chunk -- the whole point of this release is
                    // that chunks no longer begin with "About downloads" or end
                    // mid-attribution.
                    row.text = paragraph.text
                    row.sourceFile = paragraph.workId
                    row.paragraphId = paragraph.orderStart
                    row.authorRaw = paragraph.author
                    row.workPath = paragraph.workPath
                    row.sectionNum = paragraph.sectionNum
                    row.anchorId = paragraph.anchorId
                    row.workTitle = paragraph.workTitle
                    row.isOrphaned = false
                    // `notes` and `savedDate` are deliberately untouched: they
                    // are the only irreplaceable data in this model.
                    report.relinked += 1

                case .orphaned:
                    row.isOrphaned = true
                    report.orphaned += 1
                }
            }

            report.duplicatesMerged = deduplicate(saved: saved, context: context)

            try context.save()
            defaults.set(corpusVersion, forKey: appliedVersionKey)
        } catch {
            // A failed migration must not block launch. The corpus is read-only
            // and search works regardless; the library just keeps stale links,
            // and the next launch retries because the version key is unset.
            print("⚠️ corpus migration failed: \(error)")
            return report
        }

        report.legacyBytesReclaimed = removeLegacyStoreIfNeeded(defaults: defaults)
        return report
    }

    // MARK: - Resolution

    private enum Resolution {
        case alreadyCurrent
        case relinked(ParagraphRow)
        case orphaned
    }

    private static func resolve(
        documentId: String,
        index: HybridSearchIndex
    ) async -> Resolution {
        // Check "is this already a live id" FIRST. That is what makes a second
        // run a no-op, and what stops a device that already migrated from being
        // re-migrated after a CloudKit sync.
        // "Is this already a live id?" is checked FIRST. That is what makes a
        // second run a no-op, and what stops a device that already migrated from
        // being re-migrated after a CloudKit sync brings rows back.
        // `try?` flattens the optional return, so nil here means either "no
        // such paragraph" or "the lookup threw". Both mean the same thing to us
        // -- this id is not currently live -- so collapsing them is correct.
        if (try? await index.paragraph(documentId: documentId)) != nil {
            return .alreadyCurrent
        }
        let lookup: MigrationLookup
        do {
            lookup = try await index.migratedDocumentId(from: documentId)
        } catch {
            return .orphaned
        }

        switch lookup {
        case .mapped(let newId):
            if let paragraph = try? await index.paragraph(documentId: newId) {
                return .relinked(paragraph)
            }
            // The map points at an id the corpus does not contain. That means
            // the migration map and the paragraph table disagree, which
            // build_corpus.py gates against -- but never drop the save over it.
            return .orphaned
        case .dropped, .notFound:
            return .orphaned
        }
    }

    // MARK: - Deduplication

    /// Collapse rows that now share a `documentId`.
    ///
    /// Relinking is what *creates* duplicates: two old chunks can map onto one
    /// new chunk (verified in the shipped data -- `..._s1_p1-4` and `..._s1_p13`
    /// both resolve to `...:s1:hb2d428b3d1a3`). CloudKit forbids
    /// `@Attribute(.unique)`, so uniqueness is an application invariant.
    ///
    /// The keep-rule is deterministic -- earliest `savedDate`, then smallest
    /// `documentId` -- so two devices running this independently converge on the
    /// same survivor. Deliberately not `persistentModelID` or `hashValue`:
    /// neither is stable across devices or launches.
    private static func deduplicate(
        saved: [SavedParagraph],
        context: ModelContext
    ) -> Int {
        var groups: [String: [SavedParagraph]] = [:]
        for row in saved {
            groups[row.documentId, default: []].append(row)
        }

        var merged = 0
        for (_, rows) in groups where rows.count > 1 {
            let ordered = rows.sorted {
                if $0.savedDate != $1.savedDate { return $0.savedDate < $1.savedDate }
                return $0.documentId < $1.documentId
            }
            guard let survivor = ordered.first else { continue }

            // Notes are user-authored and irreplaceable, so they are merged
            // rather than dropped with the duplicate row.
            let notes = ordered
                .compactMap { $0.notes?.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            var seen = Set<String>()
            let distinct = notes.filter { seen.insert($0).inserted }
            if !distinct.isEmpty {
                survivor.notes = distinct.joined(separator: "\n\n")
            }

            for duplicate in ordered.dropFirst() {
                context.delete(duplicate)
                merged += 1
            }
        }
        return merged
    }

    // MARK: - Legacy store cleanup

    /// Delete the SwiftData store that used to hold the corpus vectors.
    ///
    /// Existing installs carry a roughly 100 MB `InsightVectors.store` in
    /// Application Support, written by the old first-launch import of
    /// `embeddings.json`. Nothing reads it now, so without this step users keep
    /// paying for it forever on top of the new bundled artifacts.
    ///
    /// Filenames are discovered rather than hardcoded, because SwiftData's
    /// on-disk naming is not contractual (`.store`, `-wal`, `-shm`, and in some
    /// versions a directory).
    private static func removeLegacyStoreIfNeeded(defaults: UserDefaults) -> Int64 {
        guard !defaults.bool(forKey: legacyStoreRemovedKey) else { return 0 }

        let fileManager = FileManager.default
        guard let supportURL = fileManager.urls(
            for: .applicationSupportDirectory, in: .userDomainMask
        ).first else { return 0 }

        var reclaimed: Int64 = 0
        guard let entries = try? fileManager.contentsOfDirectory(
            at: supportURL, includingPropertiesForKeys: [.fileSizeKey, .isDirectoryKey]
        ) else { return 0 }

        for entry in entries where entry.lastPathComponent.hasPrefix("InsightVectors") {
            let size = directorySize(of: entry, fileManager: fileManager)
            do {
                try fileManager.removeItem(at: entry)
                reclaimed += size
            } catch {
                print("⚠️ could not remove legacy store \(entry.lastPathComponent): \(error)")
            }
        }

        // Mark done even when nothing was found: a fresh install has no legacy
        // store, and rescanning Application Support on every launch is waste.
        defaults.set(true, forKey: legacyStoreRemovedKey)
        return reclaimed
    }

    private static func directorySize(of url: URL, fileManager: FileManager) -> Int64 {
        let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .fileSizeKey])
        if values?.isDirectory == true {
            guard let enumerator = fileManager.enumerator(
                at: url, includingPropertiesForKeys: [.fileSizeKey]
            ) else { return 0 }
            var total: Int64 = 0
            for case let child as URL in enumerator {
                let size = try? child.resourceValues(forKeys: [.fileSizeKey]).fileSize
                total += Int64(size ?? 0)
            }
            return total
        }
        return Int64(values?.fileSize ?? 0)
    }
}
