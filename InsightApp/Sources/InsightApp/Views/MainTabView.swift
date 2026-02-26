import SwiftUI

/// Main tab view containing Search and Settings tabs
public struct MainTabView: View {
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @State private var selectedTab = 0
    @State private var isReady = false
    @State private var loadingError: Error?
    @State private var viewModel: SearchViewModel?

    private let searchEngine: SemanticSearchEngine

    public init(searchEngine: SemanticSearchEngine) {
        self.searchEngine = searchEngine
    }

    public var body: some View {
        Group {
            if isReady, let viewModel {
                if horizontalSizeClass == .regular {
                    regularLayout(viewModel: viewModel)
                } else {
                    compactLayout(viewModel: viewModel)
                }
            } else if let error = loadingError {
                errorView(error: error)
            } else {
                loadingView
            }
        }
        .task {
            await initialize()
        }
    }

    // MARK: - Layout Views

    @ViewBuilder
    private func regularLayout(viewModel: SearchViewModel) -> some View {
        NavigationSplitView {
            SidebarView(viewModel: viewModel)
        } detail: {
            TabView(selection: $selectedTab) {
                ContentView(searchEngine: searchEngine, viewModel: viewModel)
                    .tabItem {
                        Label("Search", systemImage: "magnifyingglass")
                    }
                    .tag(0)

                LibraryView()
                    .tabItem {
                        Label("Library", systemImage: "book")
                    }
                    .tag(1)

                SettingsView(searchEngine: searchEngine)
                    .tabItem {
                        Label("About", systemImage: "info")
                    }
                    .tag(2)
            }
            .tint(.accentColor)
        }
    }

    @ViewBuilder
    private func compactLayout(viewModel: SearchViewModel) -> some View {
        TabView(selection: $selectedTab) {
            ContentView(searchEngine: searchEngine, viewModel: viewModel)
                .tabItem {
                    Label("Search", systemImage: "magnifyingglass")
                }
                .tag(0)

            LibraryView()
                .tabItem {
                    Label("Library", systemImage: "book")
                }
                .tag(1)

            SettingsView(searchEngine: searchEngine)
                .tabItem {
                    Label("About", systemImage: "info")
                }
                .tag(2)
        }
        .tint(.accentColor)
    }

    @ViewBuilder
    private func errorView(error: Error) -> some View {
        VStack(spacing: 16) {
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 48))
                .foregroundStyle(.orange)

            Text("Failed to Initialize")
                .font(.headline)

            Text(error.localizedDescription)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal)

            Button("Retry") {
                Task {
                    await initialize()
                }
            }
            .buttonStyle(.borderedProminent)
        }
    }

    private var loadingView: some View {
        VStack(spacing: 16) {
            ProgressView()
                .controlSize(.large)

            Text("Preparing Insight...")
                .font(.headline)

            Text("Loading embedding model")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }

    // MARK: - Initialization

    @MainActor
    private func initialize() async {
        loadingError = nil
        await searchEngine.prepare()

        if searchEngine.isReady {
            viewModel = SearchViewModel(searchEngine: searchEngine)
            withAnimation {
                isReady = true
            }
        } else if let error = searchEngine.error {
            loadingError = error
        }
    }
}

#Preview {
    MainTabView(searchEngine: PreviewSearchEngine.shared)
}

// Preview helper
private enum PreviewSearchEngine {
    @MainActor
    static var shared: SemanticSearchEngine {
        let vectorStore = try! VectorStore()
        return SemanticSearchEngine(vectorStore: vectorStore)
    }
}
