import SwiftUI

/// Settings and statistics view
public struct SettingsView: View {
    @State private var stats: CorpusStats?
    @AppStorage("resultFontSize") private var fontSize: Double = 17.0

    // Embedding sandbox state
    @State private var text1 = ""
    @State private var text2 = ""
    @State private var similarityResult: SimilarityResult?
    @State private var isCalculating = false
    @State private var calculationError: String?

    private let searchEngine: SemanticSearchEngine
    private let embeddingService = EmbeddingService()

    public init(searchEngine: SemanticSearchEngine) {
        self.searchEngine = searchEngine
    }

    public var body: some View {
        NavigationStack {
            Form {
                // Disclaimer - first thing the user sees on the About tab
                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("This app is an individual initiative and not authoritative. All attempts have been made to make the content in the app a faithful and accurate representation of authoritative texts, but errors could be present. The \"Read Online\" button will take you directly to the authoritative source.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)

                        Text("This app uses artificial intelligence (AI) technologies to attempt to search the Bahá'í Writings by the meaning of a phrase ('embeddings', below). It is not intended to replace the individual's personal reflection and study of a subject.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 4)
                }

                // Embedding Sandbox
                Section("Embedding Sandbox") {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Embeddings convert text into numbers that capture meaning. Similar ideas end up close together—so \"joyful\" and \"happy\" are near each other, while \"unity\" and \"estrangement\" are far apart.")
                            .font(.caption)
                            .foregroundStyle(.secondary)

                        Text("All processing happens on your device. Your text is never sent anywhere.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fontWeight(.medium)
                    }
                    .padding(.vertical, 4)

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Text 1")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        TextEditor(text: $text1)
                            .frame(minWidth: 200, maxWidth: .infinity, minHeight: 80, maxHeight: 80)
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(Color.secondary.opacity(0.3), lineWidth: 1)
                            )
                    }
                    .frame(maxWidth: .infinity)

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Text 2")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        TextEditor(text: $text2)
                            .frame(minWidth: 200, maxWidth: .infinity, minHeight: 80, maxHeight: 80)
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(Color.secondary.opacity(0.3), lineWidth: 1)
                            )
                    }
                    .frame(maxWidth: .infinity)

                    Button {
                        Task {
                            await calculateSimilarity()
                        }
                    } label: {
                        HStack {
                            if isCalculating {
                                ProgressView()
                                    .controlSize(.small)
                            }
                            Text(isCalculating ? "Calculating..." : "Calculate Similarity")
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(text1.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
                              text2.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
                              isCalculating)

                    if let result = similarityResult {
                        VStack(alignment: .leading, spacing: 8) {
                            LabeledContent("Similarity Score") {
                                Text(String(format: "%.4f", result.score))
                                    .font(.system(.body, design: .monospaced))
                                    .fontWeight(.semibold)
                                    .foregroundStyle(result.score > 0.7 ? .green : (result.score > 0.4 ? .orange : .red))
                            }
                            LabeledContent("Embedding Dimension", value: "\(result.dimension)")
                        }
                    }

                    if let error = calculationError {
                        Text(error)
                            .font(.caption)
                            .foregroundStyle(.red)
                    }
                }

                // Index statistics
                Section("Index Statistics") {
                    if let stats {
                        HStack {
                            Text("Total Paragraphs")
                            Spacer()
                            Text("\(stats.paragraphCount)")
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }

                        // Sentence vectors are the arm that fixes retrieval for
                        // content late in a long passage, so the count is worth
                        // surfacing rather than hiding.
                        HStack {
                            Text("Indexed Sentences")
                            Spacer()
                            Text("\(stats.sentenceCount)")
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }

                        ForEach(Author.allCases.filter { stats.paragraphsByAuthor[$0, default: 0] > 0 }) { author in
                            HStack {
                                Text(author.displayName)
                                Spacer()
                                Text("\(stats.paragraphsByAuthor[author, default: 0])")
                                    .foregroundStyle(.secondary)
                                    .monospacedDigit()
                            }
                        }

                        LabeledContent("Corpus", value: stats.corpusVersion)
                        LabeledContent("Model", value: stats.modelName)
                    } else {
                        HStack {
                            Text("Loading statistics...")
                            Spacer()
                            ProgressView()
                        }
                    }
                }

                // Display settings (font size)
                Section("Display") {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack {
                            Text("Result Text Size")
                            Spacer()
                            Text("\(Int(fontSize)) pt")
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }

                        HStack(spacing: 12) {
                            Button {
                                fontSize = max(12, fontSize - 1)
                            } label: {
                                Image(systemName: "textformat.size.smaller")
                            }
                            .buttonStyle(.bordered)

                            Slider(value: $fontSize, in: 12...24, step: 1)

                            Button {
                                fontSize = min(24, fontSize + 1)
                            } label: {
                                Image(systemName: "textformat.size.larger")
                            }
                            .buttonStyle(.bordered)
                        }

                        Text("Preview: This is sample result text.")
                            .font(.system(size: fontSize))
                            .foregroundStyle(.secondary)
                    }
                }

                // About section
                Section("About") {
                    LabeledContent("Version", value: "1.1.0")

                    Link(destination: URL(string: "https://www.bahai.org/library")!) {
                        Label("Bahá'í Reference Library", systemImage: "safari")
                    }

                    Text("All text is retrieved from the Bahá'í Reference Library © 2026 Bahá'í International Community")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            // Grouped style is the iOS default but not the macOS one; on macOS the
            // default .columns style doesn't scroll, so content is unreachable in a
            // short window. Setting it explicitly makes the form scroll on both.
            .formStyle(.grouped)
            .scrollDismissesKeyboard(.interactively)
            .navigationTitle("Settings")
            .task {
                await loadStats()
                await prepareEmbedding()
            }
        }
    }

    @MainActor
    private func loadStats() async {
        do {
            stats = try await searchEngine.stats()
        } catch {
            // Stats loading failed silently
        }
    }

    @MainActor
    private func prepareEmbedding() async {
        do {
            try await embeddingService.prepare()
        } catch {
            calculationError = "Failed to load embedding model: \(error.localizedDescription)"
        }
    }

    @MainActor
    private func calculateSimilarity() async {
        isCalculating = true
        calculationError = nil
        similarityResult = nil

        do {
            let embedding1 = try await embeddingService.generateEmbedding(for: text1.trimmingCharacters(in: .whitespacesAndNewlines))
            let embedding2 = try await embeddingService.generateEmbedding(for: text2.trimmingCharacters(in: .whitespacesAndNewlines))

            let score = EmbeddingService.cosineSimilarity(embedding1, embedding2)
            similarityResult = SimilarityResult(score: score, dimension: embedding1.count)
        } catch {
            calculationError = error.localizedDescription
        }

        isCalculating = false
    }
}

private struct SimilarityResult {
    let score: Float
    let dimension: Int
}

#Preview {
    SettingsView(searchEngine: SemanticSearchEngine())
}
