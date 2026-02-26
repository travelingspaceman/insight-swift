import SwiftUI

/// Reusable filter form content for use in sidebar and sheet
struct FilterContentView: View {
    @Bindable var viewModel: SearchViewModel

    var body: some View {
        // Author filter section
        Section {
            ForEach(Author.allCases) { author in
                Toggle(author.displayName, isOn: authorBinding(for: author))
            }
        } header: {
            HStack {
                Text("Filter by Author")
                Spacer()
                Button("All") {
                    viewModel.selectAllAuthors()
                }
                .font(.caption)
                Text("/")
                    .foregroundStyle(.secondary)
                Button("None") {
                    viewModel.deselectAllAuthors()
                }
                .font(.caption)
            }
        } footer: {
            Text("When no authors are selected, all authors are included in search results.")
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
    }

    // MARK: - Helpers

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

/// View for configuring search filters (sheet presentation)
public struct FilterView: View {
    @Bindable var viewModel: SearchViewModel
    @Environment(\.dismiss) private var dismiss

    public init(viewModel: SearchViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        NavigationStack {
            Form {
                FilterContentView(viewModel: viewModel)
            }
            .navigationTitle("Filters")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        dismiss()
                    }
                }
            }
        }
        #if os(iOS)
        .presentationDetents([.medium, .large])
        #endif
    }
}

#Preview {
    FilterView(viewModel: SearchViewModel(searchEngine: PreviewSearchEngine.shared))
}

// Preview helper
private enum PreviewSearchEngine {
    @MainActor
    static var shared: SemanticSearchEngine {
        let vectorStore = try! VectorStore()
        return SemanticSearchEngine(vectorStore: vectorStore)
    }
}
