import SwiftUI
import SwiftData

/// Main entry point for the Insight app
@main
public struct InsightApp: App {
    @State private var searchEngine: SemanticSearchEngine?
    @State private var savedIndex: SavedIndex?
    @State private var initError: Error?
    @State private var loadingStatus: String = "Initializing..."
    
    // Lazy container creation with error handling
    private let modelContainer: ModelContainer
    
    public init() {
        // Create model container during init
        do {
            self.modelContainer = try Self.createModelContainer()
            print("✅ Model container initialized successfully")
        } catch {
            print("⚠️ Failed to create persistent model container: \(error)")
            print("Using temporary in-memory storage")
            let schema = Schema([SavedParagraph.self])
            let config = ModelConfiguration(schema: schema, isStoredInMemoryOnly: true)
            // In-memory container should never fail; if it does, crash with a clear message
            do {
                self.modelContainer = try ModelContainer(for: schema, configurations: config)
            } catch let inMemoryError {
                fatalError("Failed to create even an in-memory ModelContainer: \(inMemoryError)")
            }
        }
    }

    public var body: some Scene {
        WindowGroup {
            Group {
                if let searchEngine, let savedIndex {
                    MainTabView(searchEngine: searchEngine)
                        // Shared saved-id set, so result rows answer "am I
                        // saved?" without querying per row.
                        .environment(savedIndex)
                } else if let error = initError {
                    ErrorView(error: error) {
                        Task {
                            await initialize()
                        }
                    }
                } else {
                    LoadingView(status: loadingStatus)
                        .task {
                            await initialize()
                        }
                }
            }
        }
        .modelContainer(modelContainer)
    }

    @MainActor
    private func initialize() async {
        // There is no longer an import step. The corpus ships prebuilt as
        // corpus.sqlite3 + corpus.paravec + corpus.sentvec and is opened
        // read-only and memory-mapped, so launch no longer parses a 69 MB JSON
        // file and writes ~100 MB into Application Support before the user can
        // search.
        loadingStatus = "Loading search engine..."
        let engine = SemanticSearchEngine()
        await engine.prepare()

        if let error = engine.error {
            self.initError = error
            return
        }

        // Relink saved paragraphs if the corpus changed, and reclaim the legacy
        // vector store. Runs before the UI appears so the library never renders
        // mid-migration.
        if let index = engine.index {
            loadingStatus = "Updating your library..."
            let report = await CorpusMigrator.runIfNeeded(
                container: modelContainer, index: index
            )
            print("📚 \(report.summary)")
        }

        self.savedIndex = SavedIndex(container: modelContainer)
        self.searchEngine = engine
    }
    
    /// Creates a model container with CloudKit sync, falling back to local-only if unavailable
    private static func createModelContainer() throws -> ModelContainer {
        let schema = Schema([SavedParagraph.self])
        let config = ModelConfiguration(
            "InsightLibrary",
            schema: schema,
            isStoredInMemoryOnly: false,
            cloudKitDatabase: .private("iCloud.com.nathanre.Insight")
        )
        return try ModelContainer(for: schema, configurations: config)
    }
}

// MARK: - Supporting Views

struct LoadingView: View {
    var status: String = "Initializing..."

    var body: some View {
        VStack(spacing: 24) {
            Image(systemName: "book.pages")
                .font(.system(size: 64))
                .foregroundStyle(.tint)

            Text("Insight")
                .font(.largeTitle)
                .fontWeight(.bold)

            ProgressView()
                .controlSize(.large)

            Text(status)
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }
}

struct ErrorView: View {
    let error: Error
    let retryAction: () -> Void

    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 48))
                .foregroundStyle(.orange)

            Text("Initialization Failed")
                .font(.headline)

            Text(error.localizedDescription)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 32)

            Button("Retry", action: retryAction)
                .buttonStyle(.borderedProminent)
        }
    }
}
