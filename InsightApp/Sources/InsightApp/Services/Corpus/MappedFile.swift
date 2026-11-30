import Foundation

/// A read-only memory mapping of a file in the app bundle.
///
/// Used for the two vector matrices (16 MB float16 paragraphs, 37 MB int8
/// sentences). Mapping rather than loading matters for footprint: mapped pages
/// are clean and file-backed, so the kernel can evict them under pressure and
/// they barely count toward the app's jetsam footprint. Reading the same 53 MB
/// into `Data` would be 53 MB of dirty memory that cannot be reclaimed.
///
/// Not `Sendable` by design. The raw pointer is only valid for this object's
/// lifetime, so instances are confined to the actor that owns them
/// (`HybridSearchIndex`) and the pointer is never handed out across an actor
/// boundary.
final class MappedFile {
    let base: UnsafeRawPointer
    let length: Int

    init(url: URL) throws {
        let descriptor = open(url.path, O_RDONLY)
        guard descriptor >= 0 else {
            throw CorpusError.cannotOpenFile(url.lastPathComponent, errno)
        }
        // The mapping outlives the descriptor, so closing here is correct and
        // avoids leaking one per mapped file.
        defer { close(descriptor) }

        var info = stat()
        guard fstat(descriptor, &info) == 0 else {
            throw CorpusError.cannotOpenFile(url.lastPathComponent, errno)
        }
        let size = Int(info.st_size)
        guard size > 0 else {
            throw CorpusError.malformedVectorFile(url.lastPathComponent, "file is empty")
        }

        guard let pointer = mmap(nil, size, PROT_READ, MAP_PRIVATE, descriptor, 0),
              pointer != MAP_FAILED
        else {
            throw CorpusError.mmapFailed(url.lastPathComponent, errno)
        }

        self.base = UnsafeRawPointer(pointer)
        self.length = size
    }

    /// Advise the kernel that the whole mapping will be read soon.
    ///
    /// Called during launch, concurrently with the Core ML model load, so the
    /// first search does not pay for ~53 MB of demand paging. Darwin has no
    /// `MAP_POPULATE`, so this is the available mechanism. Best-effort: a
    /// failure only costs page faults later.
    func prefetch() {
        _ = madvise(UnsafeMutableRawPointer(mutating: base), length, MADV_WILLNEED)
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: base), length)
    }
}

/// Errors from loading or reading the corpus artifacts.
public enum CorpusError: Error, LocalizedError {
    case resourceMissing(String)
    case cannotOpenFile(String, Int32)
    case mmapFailed(String, Int32)
    case malformedVectorFile(String, String)
    case sqliteError(String, Int32, String)
    case metadataMismatch(String)

    public var errorDescription: String? {
        switch self {
        case .resourceMissing(let name):
            return "\(name) is missing from the app bundle"
        case .cannotOpenFile(let name, let code):
            return "Could not open \(name) (errno \(code))"
        case .mmapFailed(let name, let code):
            return "Could not memory-map \(name) (errno \(code))"
        case .malformedVectorFile(let name, let detail):
            return "\(name) is malformed: \(detail)"
        case .sqliteError(let operation, let code, let message):
            return "SQLite \(operation) failed (\(code)): \(message)"
        case .metadataMismatch(let detail):
            return "Corpus/model mismatch: \(detail)"
        }
    }
}
