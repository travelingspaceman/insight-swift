import SwiftUI
import SwiftData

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
            // The mode picker. `SearchMode` has existed since the port but no
            // view referenced it and both branches behaved identically, so the
            // distinction was unreachable. It now selects the retrieval fusion
            // weights, so it changes results.
            Picker("Search mode", selection: $viewModel.searchMode) {
                ForEach(SearchMode.allCases) { mode in
                    Label(mode.rawValue, systemImage: mode.icon).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .onChange(of: viewModel.searchMode) {
                // Re-run with the new weights rather than making the user
                // re-submit; the picker is only meaningful against a query.
                if !viewModel.searchText.trimmingCharacters(
                    in: .whitespacesAndNewlines
                ).isEmpty {
                    viewModel.searchDebounced()
                }
            }

            Text(viewModel.searchMode.explanation)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)

            TextField(viewModel.searchMode.placeholder, text: $viewModel.searchText, axis: .vertical)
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

    /// Shared membership set. Replaces the per-row fetch-all this view used to
    /// run in `.task`, which meant ten or more full table scans per search.
    @Environment(SavedIndex.self) private var savedIndex
    @AppStorage("resultFontSize") private var fontSize: Double = 17.0
    @State private var isExpanded = false
    @State private var showingNotes = false
    #if os(iOS)
    @State private var showSafari = false
    #else
    @Environment(\.openURL) private var openURL
    #endif

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Main text content (tappable to expand/collapse)
            VStack(alignment: .leading, spacing: 8) {
                Text(highlightedText)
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

            // Action buttons
            HStack(spacing: 12) {
                // Save/Unsave button
                Button {
                    toggleSaved()
                } label: {
                    Label(isSaved ? "Saved" : "Save", systemImage: isSaved ? "bookmark.fill" : "bookmark")
                        .font(.subheadline)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(isSaved ? Color.accentColor.opacity(0.15) : Color.secondary.opacity(0.1))
                        .foregroundStyle(isSaved ? Color.accentColor : Color.primary)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)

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
                    .buttonStyle(.plain)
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
                    .buttonStyle(.plain)
                    #endif
                }
            }
        }
        .padding(.vertical, 4)
        .sheet(isPresented: $showingNotes) {
            SaveParagraphWithNotesView(result: result) { notes in
                savedIndex.save(result, notes: notes)
            }
        }
    }

    private var isSaved: Bool { savedIndex.isSaved(result.id) }

    /// The paragraph text with the matching sentence highlighted.
    ///
    /// The sentence arm knows which sentence earned the hit, so pointing at it
    /// saves the reader scanning a 200-word passage for the relevant line.
    ///
    /// Deliberately a background tint rather than italics: these texts are
    /// quoted scripture, and italics read as formatting that belongs to the
    /// source. Nothing the app adds should be mistakable for the original.
    ///
    /// Falls back to plain text when the result came only from the paragraph or
    /// lexical arm, or if the range does not fit -- `highlightedStringRange`
    /// re-checks bounds rather than trusting a possibly stale offset.
    private var highlightedText: AttributedString {
        var attributed = AttributedString(result.text)
        guard let range = result.highlightedStringRange else { return attributed }

        // `highlightedStringRange` indexes `result.text`; translate it into the
        // attributed string by character distance, which the two share.
        let lower = result.text.distance(from: result.text.startIndex, to: range.lowerBound)
        let upper = result.text.distance(from: result.text.startIndex, to: range.upperBound)
        let characters = attributed.characters
        guard let start = characters.index(
                  characters.startIndex, offsetBy: lower, limitedBy: characters.endIndex
              ),
              let end = characters.index(
                  characters.startIndex, offsetBy: upper, limitedBy: characters.endIndex
              )
        else { return attributed }

        attributed[start..<end].backgroundColor = Color.accentColor.opacity(0.18)
        attributed[start..<end].foregroundColor = .primary
        return attributed
    }
    
    // MARK: - Actions
    
    private func toggleSaved() {
        if isSaved {
            withAnimation { savedIndex.remove(documentId: result.id) }
        } else {
            // Collect notes before saving.
            showingNotes = true
        }
    }
}

// MARK: - Save Paragraph With Notes View

struct SaveParagraphWithNotesView: View {
    @Environment(\.dismiss) private var dismiss
    let result: ParagraphResult
    let onSave: (String?) -> Void
    
    @State private var notes: String = ""
    
    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text(result.text)
                        .font(.body)
                } header: {
                    Text("Paragraph")
                }
                
                Section {
                    TextField("Your notes (optional)...", text: $notes, axis: .vertical)
                        .lineLimit(5...15)
                } header: {
                    Text("Notes")
                } footer: {
                    Text("Add personal reflections or reminders about this passage.")
                }
            }
            .navigationTitle("Save to Library")
            #if !os(macOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") {
                        dismiss()
                    }
                }
                
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        onSave(notes.isEmpty ? nil : notes)
                        dismiss()
                    }
                }
            }
        }
    }
}

#Preview {
    ContentView(
        searchEngine: SemanticSearchEngine(),
        viewModel: SearchViewModel(searchEngine: SemanticSearchEngine())
    )
}

