import SwiftUI

/// Sidebar view for Mac/iPad containing filters and display settings
struct SidebarView: View {
    @Bindable var viewModel: SearchViewModel
    @AppStorage("resultFontSize") private var fontSize: Double = 17.0

    var body: some View {
        Form {
            FilterContentView(viewModel: viewModel)

            // Font size section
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
        }
        .navigationTitle("Filters")
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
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
