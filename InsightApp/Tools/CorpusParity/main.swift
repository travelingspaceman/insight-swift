// Parity harness: runs the Swift retrieval path over the real shipped
// artifacts and prints results as JSON, for comparison against the numpy
// oracle in eval/run_eval.py.
//
// The two implementations compute the same thing by different routes -- vDSP
// with float16/int8 widening in Swift, float32 numpy in Python -- so agreement
// is real evidence rather than a tautology. Disagreement localises the bug: the
// vector-file header layout, the rowid-to-index mapping, the text fold, or the
// fusion arithmetic.
//
// Query vectors are supplied as JSON from the Python side rather than computed
// here, so this harness isolates exactly the Swift retrieval arithmetic and does
// not also depend on a compiled Core ML model.
//
// Run via InsightApp/Tools/CorpusParity/run.sh.

import Foundation


struct QuerySpec: Decodable {
    let text: String
    let vector: [Float]
    let mode: String
}

struct Hit: Encodable {
    let documentId: String
    let score: Float
    let highlight: String?
}

struct Arm: Encodable {
    let name: String
    let documentIds: [String]
    let scores: [Float]
}

struct Output: Encodable {
    let corpusVersion: String
    let modelName: String
    let queryPrefix: String
    let paragraphCount: Int
    let sentenceCount: Int
    let foldChecks: [String: String]
    let matchExpressions: [String: String]
    let fused: [String: [Hit]]
    let arms: [String: [Arm]]
}

let arguments = CommandLine.arguments
guard arguments.count >= 3 else {
    FileHandle.standardError.write(
        Data("usage: CorpusParity <resources-dir> <queries.json>\n".utf8)
    )
    exit(2)
}

let resourcesURL = URL(fileURLWithPath: arguments[1], isDirectory: true)
let queriesURL = URL(fileURLWithPath: arguments[2])

guard let bundle = Bundle(url: resourcesURL) else {
    FileHandle.standardError.write(Data("cannot open bundle at \(arguments[1])\n".utf8))
    exit(1)
}

do {
    let index = try HybridSearchIndex(bundle: bundle)
    let specs = try JSONDecoder().decode(
        [QuerySpec].self, from: Data(contentsOf: queriesURL)
    )

    let normalizer = TextNormalizer()
    var folds: [String: String] = [:]
    for probe in [
        "Bahá’u’lláh", "Baha'u'llah", "Bahaullah", "‘Abdu’l‑Bahá",
        "Kitáb-i-Íqán", "peace—war", "well-being", "½ ² © 2026",
        "Ḥusayn Ṣáḍiq Ṭáhirih Ẓuhúr", "  the   unity \n of  mankind  ",
    ] {
        folds[probe] = normalizer.fold(probe)
    }
    var expressions: [String: String] = [:]
    for probe in ["bahaullah OR unity", "Baha'u'llah covenant", "unity", "NOT", ""] {
        expressions[probe] = normalizer.matchExpression(probe)
    }

    var fused: [String: [Hit]] = [:]
    var arms: [String: [Arm]] = [:]

    for spec in specs {
        let mode: SearchMode = spec.mode == "journal" ? .journal : .quote
        let hits = try await index.search(
            query: spec.text, queryVector: spec.vector, mode: mode, limit: 20
        )
        fused[spec.text] = hits.map {
            Hit(documentId: $0.id, score: $0.score, highlight: $0.highlightedSentence)
        }

        var armOutput: [Arm] = []
        for ranking in try await index.debugArms(
            query: spec.text, queryVector: spec.vector, limit: 20
        ) {
            var ids: [String] = []
            for row in ranking.rows {
                if let id = try await index.documentId(forRow: row) {
                    ids.append(id)
                }
            }
            armOutput.append(
                Arm(name: ranking.name, documentIds: ids, scores: ranking.scores)
            )
        }
        arms[spec.text] = armOutput
    }

    let stats = try await index.stats()
    let output = Output(
        corpusVersion: await index.corpusVersion,
        modelName: await index.modelName,
        queryPrefix: await index.queryPrefix,
        paragraphCount: stats.paragraphCount,
        sentenceCount: stats.sentenceCount,
        foldChecks: folds,
        matchExpressions: expressions,
        fused: fused,
        arms: arms
    )

    // Latency, reported to stderr so stdout stays machine-readable.
    //
    // Measured after a warm-up pass: the first search faults in ~53 MB of mapped
    // vectors, so including it would measure paging rather than retrieval.
    if ProcessInfo.processInfo.environment["BENCH"] != nil {
        await index.warmUp()
        for spec in specs {
            _ = try await index.search(
                query: spec.text, queryVector: spec.vector, mode: .quote, limit: 10
            )
        }

        var samples: [Double] = []
        for _ in 0..<20 {
            for spec in specs {
                let started = DispatchTime.now().uptimeNanoseconds
                _ = try await index.search(
                    query: spec.text, queryVector: spec.vector, mode: .quote, limit: 10
                )
                let elapsed = DispatchTime.now().uptimeNanoseconds - started
                samples.append(Double(elapsed) / 1_000_000)
            }
        }
        samples.sort()
        let p50 = samples[samples.count / 2]
        let p90 = samples[samples.count * 9 / 10]
        FileHandle.standardError.write(
            Data(
                """
                retrieval latency over \(samples.count) searches \
                (\(await index.paragraphCount) paragraphs + \
                \(await index.sentenceCount) sentences, excludes query embedding):
                  p50 \(String(format: "%.2f", p50)) ms
                  p90 \(String(format: "%.2f", p90)) ms
                  min \(String(format: "%.2f", samples[0])) ms
                  max \(String(format: "%.2f", samples[samples.count - 1])) ms

                """.utf8
            )
        )
    }

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
    FileHandle.standardOutput.write(try encoder.encode(output))
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
