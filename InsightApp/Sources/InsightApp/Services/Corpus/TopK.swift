import Foundation

/// Owns one heap-allocated float buffer for the lifetime of its owner.
///
/// Exists because an `actor`'s `deinit` is `nonisolated`, and Swift 6 forbids a
/// nonisolated deinit from touching non-`Sendable` stored properties -- so an
/// actor cannot hold an `UnsafeMutableBufferPointer` and free it itself. A plain
/// class deinit has no such restriction, so the allocation is scoped here and
/// released when the actor releases its last reference.
final class ScoreBuffer {
    let storage: UnsafeMutableBufferPointer<Float>

    init(count: Int) {
        storage = .allocate(capacity: count)
        storage.initialize(repeating: 0)
    }

    deinit {
        storage.deallocate()
    }
}

/// Selects the K highest-scoring indices from a score array.
///
/// An array-backed binary min-heap of fixed size K. The root is the weakest
/// member, so admitting a candidate is one comparison and rejection is O(1) --
/// which is the common case, since most of 98k sentences do not make a top-600.
/// Cost is O(n log K) against O(n log n) for sorting: sorting 98k floats to keep
/// 600 of them would be most of the query budget spent on results nobody sees.
struct TopK {
    private struct Entry {
        var score: Float
        var index: Int32
    }

    private var heap: [Entry]
    private let capacity: Int

    init(capacity: Int) {
        precondition(capacity > 0)
        self.capacity = capacity
        self.heap = []
        self.heap.reserveCapacity(capacity)
    }

    var isEmpty: Bool { heap.isEmpty }

    /// Score of the weakest member, or `-.infinity` while the heap is not full.
    /// Callers can use this to skip work, but `insert` checks it anyway.
    var threshold: Float {
        heap.count < capacity ? -.infinity : heap[0].score
    }

    mutating func insert(score: Float, index: Int) {
        if heap.count < capacity {
            heap.append(Entry(score: score, index: Int32(index)))
            siftUp(from: heap.count - 1)
            return
        }
        guard score > heap[0].score else { return }
        heap[0] = Entry(score: score, index: Int32(index))
        siftDown(from: 0)
    }

    /// Fill from a score buffer, optionally skipping masked rows.
    ///
    /// `excluded` is a pre-filter, not a post-filter. Dropping rows after
    /// selection would return fewer than K results whenever the filter is
    /// active -- e.g. an author filter would silently shrink the result list.
    mutating func insert(
        scores: UnsafeBufferPointer<Float>,
        count: Int,
        excluded: [Bool]? = nil
    ) {
        if let excluded {
            for index in 0..<count where !excluded[index] {
                insert(score: scores[index], index: index)
            }
        } else {
            for index in 0..<count {
                insert(score: scores[index], index: index)
            }
        }
    }

    /// Members ordered best first.
    func ranked() -> [(index: Int, score: Float)] {
        heap.sorted { $0.score > $1.score }
            .map { (index: Int($0.index), score: $0.score) }
    }

    /// Indices only, ordered best first.
    func rankedIndices() -> [Int] {
        heap.sorted { $0.score > $1.score }.map { Int($0.index) }
    }

    // MARK: - Heap internals

    private mutating func siftUp(from start: Int) {
        var child = start
        while child > 0 {
            let parent = (child - 1) / 2
            guard heap[child].score < heap[parent].score else { break }
            heap.swapAt(child, parent)
            child = parent
        }
    }

    private mutating func siftDown(from start: Int) {
        var parent = start
        let count = heap.count
        while true {
            let left = 2 * parent + 1
            let right = left + 1
            var smallest = parent
            if left < count, heap[left].score < heap[smallest].score {
                smallest = left
            }
            if right < count, heap[right].score < heap[smallest].score {
                smallest = right
            }
            guard smallest != parent else { break }
            heap.swapAt(parent, smallest)
            parent = smallest
        }
    }
}
