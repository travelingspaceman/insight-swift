import SwiftUI

#if os(iOS)
import SafariServices

/// A SwiftUI wrapper for SFSafariViewController (iOS only)
///
/// Using SFSafariViewController instead of Link ensures each URL opens
/// in a fresh browser view, properly navigating to anchor fragments.
struct SafariView: UIViewControllerRepresentable {
    let url: URL

    func makeUIViewController(context: Context) -> SFSafariViewController {
        SFSafariViewController(url: url)
    }

    func updateUIViewController(_ uiViewController: SFSafariViewController, context: Context) {}
}
#endif

/// Main content view for the Insight app
public struct ContentView: View {
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Bindable private var viewModel: SearchViewModel
    @State private var showFilters = false

    private let searchEngine: SemanticSearchEngine

    public init(searchEngine: SemanticSearchEngine, viewModel: SearchViewModel) {
        self.searchEngine = searchEngine
        self.viewModel = viewModel
    }

    public var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                // Search description
                searchDescription

                // Search input area
                searchInputArea

                // Results list
                resultsList
            }
            .navigationTitle("Insight")
            .toolbar {
                // Only show filter button on compact (iPhone) - sidebar handles filters on regular
                if horizontalSizeClass == .compact {
                    ToolbarItem(placement: .confirmationAction) {
                        Button {
                            showFilters = true
                        } label: {
                            Image(systemName: "line.3.horizontal.decrease.circle")
                                .symbolVariant(viewModel.selectedAuthors.isEmpty ? .none : .fill)
                        }
                    }
                }
            }
            .sheet(isPresented: $showFilters) {
                FilterView(viewModel: viewModel)
            }
            .alert("Error", isPresented: $viewModel.showError) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(viewModel.errorMessage ?? "An unknown error occurred")
            }
        }
    }

    // MARK: - Subviews

    private var searchDescription: some View {
        Text("Find a quote by paraphrasing or providing a theme")
            .font(.subheadline)
            .foregroundStyle(.secondary)
            .padding()
    }

    private var searchInputArea: some View {
        VStack(spacing: 12) {
            TextField("Enter your search...", text: $viewModel.searchText, axis: .vertical)
                .textFieldStyle(.roundedBorder)
                .lineLimit(3...6)
                .submitLabel(.search)
                .onSubmit {
                    Task {
                        await viewModel.search()
                    }
                }

            Button {
                Task {
                    await viewModel.search()
                }
            } label: {
                HStack {
                    if viewModel.isLoading {
                        ProgressView()
                            .tint(.white)
                    } else {
                        Image(systemName: "magnifyingglass")
                    }
                    Text("Search")
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .disabled(viewModel.isSearchDisabled)
        }
        .padding(.horizontal)
        .padding(.bottom)
    }

    private var resultsList: some View {
        Group {
            if viewModel.results.isEmpty && !viewModel.isLoading {
                ScrollView {
                    ContentUnavailableView {
                        Label("No Results", systemImage: "doc.text.magnifyingglass")
                    } description: {
                        Text("Enter a search query to find relevant passages from the Bahá'í writings.")
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                #if os(iOS)
                .scrollDismissesKeyboard(.interactively)
                #endif
            } else {
                List(viewModel.results) { result in
                    SearchResultRow(result: result)
                }
                .listStyle(.plain)
                #if os(iOS)
                .scrollDismissesKeyboard(.interactively)
                #endif
            }
        }
    }
}

// MARK: - Search Result Row

struct SearchResultRow: View {
    let result: ParagraphResult

    @AppStorage("resultFontSize") private var fontSize: Double = 17.0
    @State private var isExpanded = false
    #if os(iOS)
    @State private var showSafari = false
    #else
    @Environment(\.openURL) private var openURL
    #endif

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Main text content (tappable to expand/collapse)
            VStack(alignment: .leading, spacing: 8) {
                Text(result.text)
                    .font(.system(size: fontSize))
                    .lineLimit(isExpanded ? nil : 4)

                // Metadata
                HStack {
                    Label(result.author.displayName, systemImage: "person")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    Spacer()

                    Text(String(format: "%.1f%%", result.score * 100))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .contentShape(Rectangle())
            .onTapGesture {
                withAnimation {
                    isExpanded.toggle()
                }
            }

            // Source info
            HStack {
                Text(BahaiLibraryURLMapper.displayTitle(for: result.sourceFile))
                    .font(.caption2)
                    .foregroundStyle(.tertiary)

                Text("¶\(result.paragraphId)")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)

                Spacer()
            }

            // Read Online button - uses SFSafariViewController on iOS for proper anchor navigation
            if let url = result.libraryURL {
                #if os(iOS)
                Button {
                    showSafari = true
                } label: {
                    Label("Read Online", systemImage: "safari")
                        .font(.subheadline)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.accentColor.opacity(0.1))
                        .foregroundStyle(Color.accentColor)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                .sheet(isPresented: $showSafari) {
                    SafariView(url: url)
                        .ignoresSafeArea()
                }
                #else
                Button {
                    openURL(url)
                } label: {
                    Label("Read Online", systemImage: "safari")
                        .font(.subheadline)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.accentColor.opacity(0.1))
                        .foregroundStyle(Color.accentColor)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                #endif
            }
        }
        .padding(.vertical, 4)
    }
}

#Preview {
    ContentView(
        searchEngine: PreviewSearchEngine.shared,
        viewModel: SearchViewModel(searchEngine: PreviewSearchEngine.shared)
    )
}

// Preview helper
private enum PreviewSearchEngine {
    @MainActor
    static var shared: SemanticSearchEngine {
        let vectorStore = try! VectorStore()
        return SemanticSearchEngine(vectorStore: vectorStore)
    }
}
