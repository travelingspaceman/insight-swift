import SwiftUI
import SwiftData

/// Main entry point for the Insight app
@main
public struct InsightApp: App {
    @State private var vectorStore: VectorStore?
    @State private var searchEngine: SemanticSearchEngine?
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
            // If container creation fails, create a temporary in-memory one
            // This prevents the app from crashing
            print("⚠️ Failed to create persistent model container: \(error)")
            print("Using temporary in-memory storage")

            let schema = Schema([SavedParagraph.self])
            let config = ModelConfiguration(schema: schema, isStoredInMemoryOnly: true)
            self.modelContainer = try! ModelContainer(for: schema, configurations: config)
        }
    }

    public var body: some Scene {
        WindowGroup {
            Group {
                if let searchEngine {
                    MainTabView(searchEngine: searchEngine)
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
        do {
            loadingStatus = "Opening database..."
            let store = try VectorStore()

            // Import from bundle if database is empty
            let count = try store.count()
            if count == 0 {
                loadingStatus = "Importing writings database..."
                do {
                    let imported = try await store.importFromBundle()
                    print("Imported \(imported) vectors from bundle")
                } catch ImportError.fileNotFound {
                    // No bundled data - that's okay, database is just empty
                    print("No bundled embeddings.json found, starting with empty database")
                }
            }

            loadingStatus = "Loading search engine..."
            let engine = SemanticSearchEngine(vectorStore: store)
            self.vectorStore = store
            self.searchEngine = engine
        } catch {
            self.initError = error
        }
    }
    
    /// Creates a model container with optional CloudKit sync
    private static func createModelContainer() throws -> ModelContainer {
        let schema = Schema([SavedParagraph.self])

        // Attempt 1: Try with CloudKit sync
        let cloudConfig = ModelConfiguration(
            "InsightLibrary",
            schema: schema,
            isStoredInMemoryOnly: false,
            cloudKitDatabase: .private("iCloud.com.insight.library")
        )

        if let container = try? ModelContainer(for: schema, configurations: cloudConfig) {
            print("✅ Model container created with CloudKit sync")
            return container
        }

        // Attempt 2: Fall back to local-only (no CloudKit)
        print("⚠️ CloudKit not available, using local-only storage")
        print("💡 To enable sync: Add iCloud capability and enable CloudKit in Xcode")

        let localConfig = ModelConfiguration(
            "InsightLibrary",
            schema: schema,
            isStoredInMemoryOnly: false
        )

        return try ModelContainer(for: schema, configurations: localConfig)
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
