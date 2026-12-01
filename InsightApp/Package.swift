// swift-tools-version: 6.0
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "InsightApp",
    platforms: [
        .iOS(.v18),
        .macOS(.v15)
    ],
    products: [
        .library(
            name: "InsightApp",
            targets: ["InsightApp"]
        ),
    ],
    dependencies: [],
    targets: [
        .target(
            name: "InsightApp",
            dependencies: [],
            path: "Sources/InsightApp",
            resources: [
                // Query encoder (bge-small-en-v1.5, CLS pooling, L2-normalised,
                // traced at a fixed 192-token shape). `.process` compiles the
                // .mlpackage to .mlmodelc, which is what EmbeddingService loads.
                .process("Resources/QueryEncoder.mlpackage"),
                // WordPiece vocabulary belonging to that model. Emitted by
                // convert_to_coreml.py; not interchangeable between models.
                .copy("Resources/vocab.txt"),
                // Prebuilt corpus: metadata + text + contentless FTS5 index +
                // sentence offsets + the document-id migration map, plus the two
                // vector matrices. Read-only and memory-mapped, so there is no
                // first-launch import.
                .copy("Resources/corpus.sqlite3"),
                .copy("Resources/corpus.paravec"),
                .copy("Resources/corpus.sentvec"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v6)
            ],
            linkerSettings: [
                // FTS5 and bm25() live in the system SQLite. `import SQLite3`
                // resolves through the SDK module map, but SwiftPM still needs
                // the library on the link line.
                .linkedLibrary("sqlite3")
            ]
        ),
        .testTarget(
            name: "InsightAppTests",
            dependencies: ["InsightApp"],
            path: "Tests"
        ),
    ]
)
