import Foundation
import SQLite3

/// One corpus paragraph, as read out of `corpus.sqlite3`.
///
/// `Sendable`, because it crosses the actor boundary from `HybridSearchIndex`
/// to the migrator and the UI. File scope rather than nested inside
/// `CorpusDatabase` so it can appear in public API without making the whole
/// database class public.
public struct ParagraphRow: Sendable {
    public let rowid: Int
    public let documentId: String
    public let text: String
    public let workId: String
    public let workPath: String
    public let workTitle: String
    public let author: String
    public let sectionNum: Int
    public let anchorId: String?
    public let orderStart: Int
}

/// Outcome of looking up a previously shipped document id in the migration map.
///
/// An explicit enum rather than a nested `String??`. The three cases are
/// genuinely distinct and the migrator acts on each differently, so naming them
/// is worth more than brevity -- and `try?` over a nested optional collapses to
/// `String???`, which is unreadable and easy to get subtly wrong.
public enum MigrationLookup: Sendable, Equatable {
    /// Not present in the map. Either not ours, or already migrated.
    case notFound
    /// Present with a NULL target: the source paragraph was dropped as website
    /// chrome. A definite answer, not a failure.
    case dropped
    /// Relinks to this current document id.
    case mapped(String)
}

/// Read-only access to `corpus.sqlite3`: paragraph metadata, the FTS5/BM25
/// index, sentence offsets, and the document-id migration map.
///
/// Uses the SQLite C API directly. That needs no package dependency -- the SDK
/// module map links `libsqlite3` -- and it is the only way to reach FTS5, which
/// SwiftData does not expose. Apple's system SQLite ships FTS5 with the `porter`
/// stemmer and the `bm25()` ranking function, so the lexical arm costs nothing
/// but this file.
///
/// Not `Sendable`: `sqlite3*` is opened `NOMUTEX` and all access is serialised
/// by the owning actor.
final class CorpusDatabase {
    private var handle: OpaquePointer?

    /// Prepared statements are cached and reset rather than re-prepared. Query
    /// planning for the FTS join is not free, and search runs it per keystroke.
    private var statements: [String: OpaquePointer] = [:]

    /// SQLite's special "copy this string" destructor sentinel. There is no
    /// symbol for it in the Swift overlay.
    private static let transientDestructor = unsafeBitCast(
        -1, to: sqlite3_destructor_type.self
    )

    init(url: URL) throws {
        // READONLY never writes a journal, so the bundle path works directly.
        // The usual "copy the seed database into Documents on first launch"
        // pattern would duplicate ~48 MB for no benefit.
        // NOMUTEX is safe because the owning actor serialises all calls.
        let flags = SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX
        guard sqlite3_open_v2(url.path, &handle, flags, nil) == SQLITE_OK else {
            let message = handle.map { String(cString: sqlite3_errmsg($0)) } ?? "unknown"
            sqlite3_close(handle)
            handle = nil
            throw CorpusError.sqliteError("open", SQLITE_CANTOPEN, message)
        }
        // Read text through the page cache as mapped memory rather than via
        // read() syscalls.
        sqlite3_exec(handle, "PRAGMA mmap_size = 268435456", nil, nil, nil)
    }

    deinit {
        for (_, statement) in statements {
            sqlite3_finalize(statement)
        }
        sqlite3_close(handle)
    }

    // MARK: - Statement helpers

    /// Run `body` against a cached prepared statement, resetting it on the way
    /// out.
    ///
    /// Resetting *after* use rather than before the next use is the whole point
    /// of this helper. A statement left parked on `SQLITE_ROW` -- which every
    /// single-row read here does, because it steps once and returns -- holds
    /// SQLite's implicit read transaction open, and with it a shared `fcntl`
    /// lock on corpus.sqlite3. iOS kills a process that is suspended while
    /// holding a database lock (`0xdead10cc`), so "search, lock the phone"
    /// terminated the app on the next unlock. Resetting here makes that
    /// impossible to reintroduce by adding another query.
    private func withStatement<T>(
        _ sql: String,
        _ body: (OpaquePointer) throws -> T
    ) throws -> T {
        let statement = try prepared(sql)
        defer {
            sqlite3_reset(statement)
            sqlite3_clear_bindings(statement)
        }
        return try body(statement)
    }

    private func prepared(_ sql: String) throws -> OpaquePointer {
        if let cached = statements[sql] {
            sqlite3_reset(cached)
            sqlite3_clear_bindings(cached)
            return cached
        }
        var statement: OpaquePointer?
        let status = sqlite3_prepare_v3(
            handle, sql, -1, UInt32(SQLITE_PREPARE_PERSISTENT), &statement, nil
        )
        guard status == SQLITE_OK, let statement else {
            throw CorpusError.sqliteError("prepare", status, lastErrorMessage)
        }
        statements[sql] = statement
        return statement
    }

    private var lastErrorMessage: String {
        handle.map { String(cString: sqlite3_errmsg($0)) } ?? "unknown"
    }

    private func bind(_ statement: OpaquePointer, _ index: Int32, _ value: String) {
        _ = value.withCString {
            sqlite3_bind_text(statement, index, $0, -1, Self.transientDestructor)
        }
    }

    private static func column(_ statement: OpaquePointer, _ index: Int32) -> String? {
        guard let bytes = sqlite3_column_text(statement, index) else { return nil }
        return String(cString: bytes)
    }

    // MARK: - Metadata

    func metadata() throws -> [String: String] {
        try withStatement("SELECT key, value FROM corpus_meta") { statement in
            var result: [String: String] = [:]
            while sqlite3_step(statement) == SQLITE_ROW {
                if let key = Self.column(statement, 0), let value = Self.column(statement, 1) {
                    result[key] = value
                }
            }
            return result
        }
    }

    /// `is_apparatus` for every paragraph, indexed by vector row (`rowid - 1`).
    ///
    /// Loaded once at startup as the exclusion mask for the vector arms:
    /// citation blobs are kept searchable lexically but score absurdly well
    /// semantically, because a wall of scripture references resembles every
    /// scriptural query.
    func apparatusMask(count: Int) throws -> [Bool] {
        var mask = [Bool](repeating: false, count: count)
        try withStatement(
            "SELECT rowid, is_apparatus FROM paragraphs WHERE is_apparatus = 1"
        ) { statement in
            while sqlite3_step(statement) == SQLITE_ROW {
                let row = Int(sqlite3_column_int64(statement, 0)) - 1
                if row >= 0, row < count {
                    mask[row] = true
                }
            }
        }
        return mask
    }

    /// `author_ord` for every paragraph, indexed by vector row.
    func authorOrdinals(count: Int) throws -> [Int32] {
        var ordinals = [Int32](repeating: 0, count: count)
        try withStatement(
            "SELECT rowid, author_ord FROM paragraphs ORDER BY rowid"
        ) { statement in
            while sqlite3_step(statement) == SQLITE_ROW {
                let row = Int(sqlite3_column_int64(statement, 0)) - 1
                if row >= 0, row < count {
                    ordinals[row] = sqlite3_column_int(statement, 1)
                }
            }
        }
        return ordinals
    }

    /// Maps each author string in the corpus to its `author_ord`.
    ///
    /// Read from the data rather than assuming `Author.allCases` happens to be
    /// in the same order as the build script's `AUTHOR_ORDER`. Those two lists
    /// do currently agree, which is exactly what makes the assumption dangerous:
    /// it would keep working until someone reordered the enum, and then silently
    /// filter for the wrong author.
    func authorOrdinalMap() throws -> [String: Int32] {
        try withStatement(
            """
            SELECT DISTINCT w.author, p.author_ord FROM paragraphs p
            JOIN works w ON w.work_rowid = p.work_rowid
            """
        ) { statement in
            var result: [String: Int32] = [:]
            while sqlite3_step(statement) == SQLITE_ROW {
                if let author = Self.column(statement, 0) {
                    result[author] = sqlite3_column_int(statement, 1)
                }
            }
            return result
        }
    }

    /// Parent paragraph row for every sentence, indexed by sentence vector row.
    func sentenceParents(count: Int) throws -> [Int32] {
        var parents = [Int32](repeating: 0, count: count)
        try withStatement(
            "SELECT rowid, paragraph_rowid FROM sentences ORDER BY rowid"
        ) { statement in
            while sqlite3_step(statement) == SQLITE_ROW {
                let row = Int(sqlite3_column_int64(statement, 0)) - 1
                if row >= 0, row < count {
                    parents[row] = Int32(sqlite3_column_int64(statement, 1) - 1)
                }
            }
        }
        return parents
    }

    // MARK: - Hydration

    func paragraph(rowid: Int) throws -> ParagraphRow? {
        try withStatement(
            """
            SELECT p.rowid, p.document_id, p.text, w.work_id, w.work_path,
                   w.work_title, w.author, p.section_num, p.anchor_id, p.order_start
            FROM paragraphs p JOIN works w ON w.work_rowid = p.work_rowid
            WHERE p.rowid = ?1
            """
        ) { statement in
            sqlite3_bind_int64(statement, 1, Int64(rowid))
            guard sqlite3_step(statement) == SQLITE_ROW else { return nil }
            // Every column is copied into Swift storage before this closure
            // returns, so the reset that follows cannot invalidate the row.
            return Self.paragraphRow(from: statement)
        }
    }

    /// Read a hydrated paragraph out of a statement positioned on a row.
    ///
    /// Shared by the rowid and document-id lookups, which select the same ten
    /// columns in the same order -- the kind of duplication that quietly rots
    /// when only one copy gets a new column.
    private static func paragraphRow(from statement: OpaquePointer) -> ParagraphRow {
        ParagraphRow(
            rowid: Int(sqlite3_column_int64(statement, 0)),
            documentId: column(statement, 1) ?? "",
            text: column(statement, 2) ?? "",
            workId: column(statement, 3) ?? "",
            workPath: column(statement, 4) ?? "",
            workTitle: column(statement, 5) ?? "",
            author: column(statement, 6) ?? "Other",
            sectionNum: Int(sqlite3_column_int64(statement, 7)),
            anchorId: column(statement, 8),
            orderStart: Int(sqlite3_column_int64(statement, 9))
        )
    }

    /// UTF-16 offset and length of one sentence within its parent's text.
    func sentenceRange(sentenceRowid: Int) throws -> (start: Int, length: Int)? {
        try withStatement(
            "SELECT utf16_start, utf16_len FROM sentences WHERE rowid = ?1"
        ) { statement in
            sqlite3_bind_int64(statement, 1, Int64(sentenceRowid))
            guard sqlite3_step(statement) == SQLITE_ROW else { return nil }
            return (
                start: Int(sqlite3_column_int64(statement, 0)),
                length: Int(sqlite3_column_int64(statement, 1))
            )
        }
    }

    // MARK: - Lexical arm

    /// BM25 search over the folded text index.
    ///
    /// `bm25()` returns a *negative* score where more negative is better, hence
    /// `ORDER BY ... ASC`. Returns vector row indices (`rowid - 1`).
    ///
    /// The join onto `paragraphs` is required because the FTS table is
    /// contentless and so cannot carry `author_ord` or `is_apparatus`.
    func bm25Search(
        matchExpression: String,
        limit: Int,
        authorOrdinals: [Int32]? = nil
    ) throws -> [Int] {
        guard !matchExpression.isEmpty else { return [] }

        let authorClause: String
        if let authorOrdinals, !authorOrdinals.isEmpty {
            let placeholders = authorOrdinals.map { _ in "?" }.joined(separator: ",")
            authorClause = " AND p.author_ord IN (\(placeholders))"
        } else {
            authorClause = ""
        }

        return try withStatement(
            """
            SELECT f.rowid FROM paragraphs_fts f
            JOIN paragraphs p ON p.rowid = f.rowid
            WHERE paragraphs_fts MATCH ?1 AND p.is_apparatus = 0\(authorClause)
            ORDER BY bm25(paragraphs_fts) ASC
            LIMIT ?2
            """
        ) { statement in
            bind(statement, 1, matchExpression)
            sqlite3_bind_int64(statement, 2, Int64(limit))
            if let authorOrdinals {
                for (offset, ordinal) in authorOrdinals.enumerated() {
                    sqlite3_bind_int(statement, Int32(3 + offset), ordinal)
                }
            }

            var rows: [Int] = []
            rows.reserveCapacity(limit)
            while sqlite3_step(statement) == SQLITE_ROW {
                rows.append(Int(sqlite3_column_int64(statement, 0)) - 1)
            }
            return rows
        }
    }

    /// Paragraphs containing the query as an exact phrase.
    ///
    /// Issued as a separate query rather than folded into the OR expression:
    /// FTS5 scores a whole MATCH expression, not its branches, so there is no
    /// way to read "did the phrase match" out of a combined query.
    ///
    /// A malformed phrase is treated as "no phrase matches" rather than an
    /// error -- this only drives a ranking bonus, so failing the whole search
    /// over it would be wrong.
    func phraseMatches(phraseExpression: String, limit: Int) -> Set<Int> {
        guard !phraseExpression.isEmpty else { return [] }
        let rows = try? withStatement(
            """
            SELECT rowid FROM paragraphs_fts WHERE paragraphs_fts MATCH ?1
            ORDER BY bm25(paragraphs_fts) ASC LIMIT ?2
            """
        ) { statement -> Set<Int> in
            bind(statement, 1, phraseExpression)
            sqlite3_bind_int64(statement, 2, Int64(limit))

            var rows: Set<Int> = []
            while sqlite3_step(statement) == SQLITE_ROW {
                rows.insert(Int(sqlite3_column_int64(statement, 0)) - 1)
            }
            return rows
        }
        return rows ?? []
    }

    // MARK: - Migration

    func migratedDocumentId(from oldId: String) throws -> MigrationLookup {
        try withStatement(
            "SELECT new_document_id FROM id_migration WHERE old_document_id = ?1"
        ) { statement in
            bind(statement, 1, oldId)
            guard sqlite3_step(statement) == SQLITE_ROW else { return .notFound }
            guard let newId = Self.column(statement, 0) else { return .dropped }
            return .mapped(newId)
        }
    }

    func paragraph(documentId: String) throws -> ParagraphRow? {
        try withStatement(
            """
            SELECT p.rowid, p.document_id, p.text, w.work_id, w.work_path,
                   w.work_title, w.author, p.section_num, p.anchor_id, p.order_start
            FROM paragraphs p JOIN works w ON w.work_rowid = p.work_rowid
            WHERE p.document_id = ?1
            """
        ) { statement in
            bind(statement, 1, documentId)
            guard sqlite3_step(statement) == SQLITE_ROW else { return nil }
            return Self.paragraphRow(from: statement)
        }
    }

    // MARK: - Stats

    func count(table: String) throws -> Int {
        // Table name is interpolated, not bound: SQLite cannot parameterise an
        // identifier. Callers are internal and pass literals only.
        try withStatement("SELECT COUNT(*) FROM \(table)") { statement in
            guard sqlite3_step(statement) == SQLITE_ROW else { return 0 }
            return Int(sqlite3_column_int64(statement, 0))
        }
    }

    func countByAuthor() throws -> [String: Int] {
        try withStatement(
            """
            SELECT w.author, COUNT(*) FROM paragraphs p
            JOIN works w ON w.work_rowid = p.work_rowid
            GROUP BY w.author
            """
        ) { statement in
            var result: [String: Int] = [:]
            while sqlite3_step(statement) == SQLITE_ROW {
                if let author = Self.column(statement, 0) {
                    result[author] = Int(sqlite3_column_int64(statement, 1))
                }
            }
            return result
        }
    }
}
