import Accelerate
import Foundation

/// A memory-mapped matrix of embedding vectors, scored against a query with
/// Accelerate.
///
/// File layout is written by `build_corpus.py` (`write_vector_file`):
///
///     offset size field
///     0      4    magic "IVEC"
///     4      2    format version (currently 1)
///     6      2    dtype: 1 = float16, 2 = int8
///     8      4    count
///     12     4    dim
///     16     4    scale (float32; 1.0 for float16)
///     20     4    reserved
///     24     8    payload bytes
///     32     32   sha256 of payload
///     64     ...  row-major payload
///
/// The header is padded to 64 bytes so the payload starts 64-byte aligned. That
/// is load-bearing rather than cosmetic: `mmap` returns page-aligned memory and
/// 64 divides the page size, which is what makes reading the payload as
/// `Float16` well defined. At an odd offset it would be undefined behaviour.
///
/// Scoring is one tiled matrix-vector product per call. Accelerate has **no
/// integer GEMV** -- `cblas.h` exposes only `cblas_{s,d,c,z}gemv`, the BNNS
/// integer paths are superseded by `BNNSGraph`, and `SIMD16<Int8>` offers no
/// horizontal multiply-accumulate in Swift. So both dtypes widen a tile to
/// float32 and run the same kernel; only the widening differs.
///
/// `vDSP_mmul` rather than `cblas_sgemv`: the CBLAS entry points are deprecated
/// in favour of an ILP64 interface that requires `-DACCELERATE_NEW_LAPACK` to be
/// set consistently, and this package is built two ways (SwiftPM and the Xcode
/// project). Coupling the numeric core to a flag that must match in both is a
/// worse trade than using the non-deprecated vDSP entry point, which reaches the
/// same tuned kernels.
///
/// Because every vector is L2-normalised (enforced by `build_corpus.py`), a
/// plain dot product *is* cosine similarity. No norms are computed at query
/// time.
final class VectorMatrix {
    enum DataType: UInt16 {
        case float16 = 1
        case int8 = 2

        var bytesPerComponent: Int {
            switch self {
            case .float16: return 2
            case .int8: return 1
            }
        }
    }

    let count: Int
    let dimension: Int
    let dataType: DataType
    /// Dequantisation scale. Recorded for display only: the retrieval path fuses
    /// on ranks, which a positive scalar cannot change.
    let scale: Float

    private let file: MappedFile
    private let payload: UnsafeRawPointer

    /// Rows widened per `cblas_sgemv` call. 8192 x 384 float32 = 12.6 MB,
    /// allocated once and reused, so a query makes no allocations.
    private static let tileRows = 8192
    private var scratch: UnsafeMutableBufferPointer<Float>

    private static let magic: UInt32 = 0x4345_5649  // "IVEC" little-endian
    private static let headerBytes = 64

    init(url: URL, expectedDimension: Int) throws {
        let name = url.lastPathComponent
        let file = try MappedFile(url: url)
        self.file = file

        guard file.length >= Self.headerBytes else {
            throw CorpusError.malformedVectorFile(name, "shorter than its header")
        }

        // Validate before touching the payload. A truncated mapping delivers
        // SIGBUS on access, which no `do`/`catch` can trap -- so the size check
        // below is the only thing standing between a corrupt download and a
        // crash with no diagnostics.
        let magic = file.base.loadUnaligned(fromByteOffset: 0, as: UInt32.self)
        guard magic == Self.magic else {
            throw CorpusError.malformedVectorFile(name, "bad magic 0x\(String(magic, radix: 16))")
        }
        let version = file.base.loadUnaligned(fromByteOffset: 4, as: UInt16.self)
        guard version == 1 else {
            throw CorpusError.malformedVectorFile(name, "unsupported format version \(version)")
        }
        let rawType = file.base.loadUnaligned(fromByteOffset: 6, as: UInt16.self)
        guard let dataType = DataType(rawValue: rawType) else {
            throw CorpusError.malformedVectorFile(name, "unknown dtype \(rawType)")
        }

        let count = Int(file.base.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
        let dimension = Int(file.base.loadUnaligned(fromByteOffset: 12, as: UInt32.self))
        let scale = file.base.loadUnaligned(fromByteOffset: 16, as: Float32.self)
        let payloadBytes = Int(file.base.loadUnaligned(fromByteOffset: 24, as: UInt64.self))

        guard dimension == expectedDimension else {
            throw CorpusError.malformedVectorFile(
                name, "dimension \(dimension) != expected \(expectedDimension)"
            )
        }
        guard count > 0 else {
            throw CorpusError.malformedVectorFile(name, "no vectors")
        }
        guard payloadBytes == count * dimension * dataType.bytesPerComponent else {
            throw CorpusError.malformedVectorFile(
                name, "payload size \(payloadBytes) inconsistent with \(count)x\(dimension)"
            )
        }
        guard Self.headerBytes + payloadBytes == file.length else {
            throw CorpusError.malformedVectorFile(
                name,
                "truncated: header declares \(Self.headerBytes + payloadBytes) bytes, "
                    + "file is \(file.length)"
            )
        }

        self.count = count
        self.dimension = dimension
        self.dataType = dataType
        self.scale = dataType == .float16 ? 1.0 : scale
        self.payload = file.base.advanced(by: Self.headerBytes)

        let tileCapacity = min(count, Self.tileRows) * dimension
        self.scratch = UnsafeMutableBufferPointer<Float>.allocate(capacity: tileCapacity)
        self.scratch.initialize(repeating: 0)
    }

    deinit {
        scratch.deallocate()
    }

    func prefetch() {
        file.prefetch()
    }

    /// Score every vector against `query`, writing cosine similarities into
    /// `scores`.
    ///
    /// - Parameters:
    ///   - query: a unit-length vector of length `dimension`.
    ///   - scores: destination of length `count`.
    func score(query: [Float], into scores: UnsafeMutableBufferPointer<Float>) {
        precondition(query.count == dimension, "query dimension mismatch")
        precondition(scores.count >= count, "score buffer too small")

        let tileRows = min(count, Self.tileRows)
        let componentSize = dataType.bytesPerComponent

        query.withUnsafeBufferPointer { queryBuffer in
            guard let queryBase = queryBuffer.baseAddress,
                  let scratchBase = scratch.baseAddress,
                  let scoreBase = scores.baseAddress
            else { return }

            var row = 0
            while row < count {
                let rows = min(tileRows, count - row)
                let tile = payload.advanced(by: row * dimension * componentSize)

                switch dataType {
                case .float16:
                    // vImage is the fastest bulk float16 -> float32 path on Apple
                    // platforms, and unlike the `Float16` type it carries no
                    // availability constraints.
                    var source = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: tile),
                        height: 1,
                        width: vImagePixelCount(rows * dimension),
                        rowBytes: rows * dimension * 2
                    )
                    var destination = vImage_Buffer(
                        data: scratchBase,
                        height: 1,
                        width: vImagePixelCount(rows * dimension),
                        rowBytes: rows * dimension * 4
                    )
                    vImageConvert_Planar16FtoPlanarF(&source, &destination, 0)

                case .int8:
                    // Int8 has alignment 1, so binding the mapped bytes to Int8
                    // is always well defined regardless of offset.
                    let signed = tile.assumingMemoryBound(to: Int8.self)
                    vDSP_vflt8(signed, 1, scratchBase, 1, vDSP_Length(rows * dimension))
                }

                // scores[rows x 1] = tile[rows x dimension] * query[dimension x 1]
                vDSP_mmul(
                    scratchBase, 1,
                    queryBase, 1,
                    scoreBase.advanced(by: row), 1,
                    vDSP_Length(rows),      // M
                    vDSP_Length(1),         // N
                    vDSP_Length(dimension)  // P
                )

                row += rows
            }
        }

        // int8 rows are quantised, so the raw dot product is off by the scale.
        // Applied for display only -- rank order is already correct without it.
        if dataType == .int8, scale != 1.0 {
            var factor = scale
            vDSP_vsmul(scores.baseAddress!, 1, &factor, scores.baseAddress!, 1, vDSP_Length(count))
        }
    }
}
