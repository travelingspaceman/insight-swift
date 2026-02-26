import SwiftUI

/// Sidebar view for Mac/iPad containing filters and display settings
struct SidebarView: View {
    @Bindable var viewModel: SearchViewModel
    @AppStorage("resultFontSize") private var fontSize: Double = 17.0

    var body: some View {
        List {
            // Author filter section
            Section {
                ForEach(Author.allCases) { author in
                    Toggle(author.displayName, isOn: authorBinding(for: author))
                }
                Text("When no authors are selected, all authors are included.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .listRowSeparator(.hidden)
            } header: {
                HStack(spacing: 4) {
                    Text("Filter by Author")
                    Spacer(minLength: 4)
                    Button("All") { viewModel.selectAllAuthors() }
                        .buttonStyle(.borderless)
                        .font(.caption)
                    Text("/")
                        .foregroundStyle(.secondary)
                        .font(.caption)
                    Button("None") { viewModel.deselectAllAuthors() }
                        .buttonStyle(.borderless)
                        .font(.caption)
                }
            }

            // Result count section
            Section("Number of Results") {
                Stepper("\(viewModel.resultCount) results", value: $viewModel.resultCount, in: 1...20)
            }

            // Reset section
            Section {
                Button("Reset All Filters", role: .destructive) {
                    viewModel.resetFilters()
                }
            }

            // Display section
            Section("Display") {
                LabeledContent("Text Size") {
                    Text("\(Int(fontSize)) pt")
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
                Slider(value: $fontSize, in: 12...24, step: 1)
                Text("Preview: This is sample result text.")
                    .font(.system(size: fontSize))
                    .foregroundStyle(.secondary)
                    .listRowSeparator(.hidden)
            }
        }
        .listStyle(.sidebar)
        #if !os(iOS)
        .navigationSplitViewColumnWidth(min: 220, ideal: 250)
        #endif
    }

    private func authorBinding(for author: Author) -> Binding<Bool> {
        Binding(
            get: { viewModel.selectedAuthors.contains(author) },
            set: { isSelected in
                if isSelected {
                    viewModel.selectedAuthors.insert(author)
                } else {
                    viewModel.selectedAuthors.remove(author)
                }
            }
        )
    }
}

#Preview {
    NavigationStack {
        SidebarView(viewModel: SearchViewModel(searchEngine: PreviewSearchEngine.shared))
    }
}

// Preview helper
private enum PreviewSearchEngine {
    @MainActor
    static var shared: SemanticSearchEngine {
        let vectorStore = try! VectorStore()
        return SemanticSearchEngine(vectorStore: vectorStore)
    }
}
