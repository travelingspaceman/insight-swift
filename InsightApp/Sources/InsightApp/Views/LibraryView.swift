import SwiftUI
import SwiftData

#if os(iOS)
import SafariServices
#endif

/// View displaying the user's personal library of saved paragraphs
public struct LibraryView: View {
    @Environment(\.modelContext) private var modelContext
    @Query(sort: \SavedParagraph.savedDate, order: .reverse) private var savedParagraphs: [SavedParagraph]
    @AppStorage("resultFontSize") private var fontSize: Double = 17.0
    
    @State private var searchText = ""
    @State private var selectedAuthor: Author?
    @State private var editingParagraph: SavedParagraph?
    
    public init() {}
    
    private var filteredParagraphs: [SavedParagraph] {
        var filtered = savedParagraphs
        
        // Filter by search text
        if !searchText.isEmpty {
            filtered = filtered.filter { paragraph in
                paragraph.text.localizedCaseInsensitiveContains(searchText) ||
                paragraph.notes?.localizedCaseInsensitiveContains(searchText) == true
            }
        }
        
        // Filter by author
        if let author = selectedAuthor {
            filtered = filtered.filter { $0.author == author }
        }
        
        return filtered
    }
    
    public var body: some View {
        NavigationStack {
            Group {
                if savedParagraphs.isEmpty {
                    emptyLibraryView
                } else {
                    libraryList
                }
            }
            .navigationTitle("Library")
            .searchable(text: $searchText, prompt: "Search saved paragraphs")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Menu {
                        Picker("Filter by Author", selection: $selectedAuthor) {
                            Text("All Authors").tag(nil as Author?)
                            Divider()
                            ForEach(Author.allCases) { author in
                                Text(author.displayName).tag(author as Author?)
                            }
                        }
                    } label: {
                        Image(systemName: "line.3.horizontal.decrease.circle")
                            .symbolVariant(selectedAuthor == nil ? .none : .fill)
                    }
                }
            }
            .sheet(item: $editingParagraph) { paragraph in
                EditNotesView(paragraph: paragraph)
            }
        }
    }
    
    // MARK: - Subviews
    
    private var emptyLibraryView: some View {
        ContentUnavailableView {
            Label("No Saved Paragraphs", systemImage: "book.closed")
        } description: {
            Text("Paragraphs you save will appear here.\nTap the bookmark icon when viewing search results to save them.")
        }
    }
    
    private var libraryList: some View {
        List {
            if filteredParagraphs.isEmpty {
                ContentUnavailableView.search(text: searchText)
            } else {
                ForEach(filteredParagraphs) { paragraph in
                    SavedParagraphRow(
                        paragraph: paragraph,
                        fontSize: fontSize,
                        onEdit: { editingParagraph = paragraph }
                    )
                    .swipeActions(edge: .trailing, allowsFullSwipe: true) {
                        Button(role: .destructive) {
                            deleteParagraph(paragraph)
                        } label: {
                            Label("Delete", systemImage: "trash")
                        }
                    }
                }
            }
        }
        .listStyle(.plain)
    }
    
    // MARK: - Actions
    
    private func deleteParagraph(_ paragraph: SavedParagraph) {
        withAnimation {
            modelContext.delete(paragraph)
        }
    }
}

// MARK: - Saved Paragraph Row

struct SavedParagraphRow: View {
    let paragraph: SavedParagraph
    let fontSize: Double
    let onEdit: () -> Void
    
    @State private var isExpanded = false
    #if os(iOS)
    @State private var showSafari = false
    #else
    @Environment(\.openURL) private var openURL
    #endif
    
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Main text content (tappable to expand/collapse)
            Button {
                withAnimation {
                    isExpanded.toggle()
                }
            } label: {
                VStack(alignment: .leading, spacing: 8) {
                    Text(paragraph.text)
                        .font(.system(size: fontSize))
                        .lineLimit(isExpanded ? nil : 4)

                    // Metadata
                    HStack {
                        Label(paragraph.author.displayName, systemImage: "person")
                            .font(.caption)
                            .foregroundStyle(.secondary)

                        Spacer()

                        Text(paragraph.savedDate, style: .date)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            
            // User notes
            if let notes = paragraph.notes, !notes.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Label("Notes", systemImage: "note.text")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                    
                    Text(notes)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .padding(8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.secondary.opacity(0.1))
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
            }
            
            // Source info
            HStack {
                Text(BahaiLibraryURLMapper.displayTitle(for: paragraph.sourceFile))
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                
                if paragraph.isOrphaned {
                    // The source paragraph no longer exists in the corpus --
                    // usually website chrome that is now filtered out. The text
                    // and notes are intact (this model is denormalised), so the
                    // save is kept and simply marked rather than deleted.
                    Label("Source text changed", systemImage: "exclamationmark.triangle")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                }

                Text("¶\(paragraph.paragraphId)")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                
                Spacer()
            }
            
            // Action buttons
            HStack(spacing: 12) {
                Button {
                    onEdit()
                } label: {
                    Label("Edit Notes", systemImage: "square.and.pencil")
                        .font(.subheadline)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.secondary.opacity(0.1))
                        .foregroundStyle(Color.primary)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)

                if let url = paragraph.libraryURL {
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
    }
}

// MARK: - Edit Notes View

struct EditNotesView: View {
    @Environment(\.dismiss) private var dismiss
    let paragraph: SavedParagraph
    
    @State private var notes: String
    
    init(paragraph: SavedParagraph) {
        self.paragraph = paragraph
        self._notes = State(initialValue: paragraph.notes ?? "")
    }
    
    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text(paragraph.text)
                        .font(.body)
                } header: {
                    Text("Paragraph")
                }
                
                Section {
                    TextField("Your notes...", text: $notes, axis: .vertical)
                        .lineLimit(5...15)
                } header: {
                    Text("Notes")
                } footer: {
                    Text("Add personal reflections or reminders about this passage.")
                }
            }
            .navigationTitle("Edit Notes")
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
                        saveNotes()
                    }
                }
            }
        }
    }
    
    private func saveNotes() {
        paragraph.notes = notes.isEmpty ? nil : notes
        dismiss()
    }
}

#Preview("With Saved Paragraphs") {
    let config = ModelConfiguration(isStoredInMemoryOnly: true)
    let container = try! ModelContainer(for: SavedParagraph.self, configurations: config)
    
    // Add sample data
    let sample1 = SavedParagraph(
        documentId: "sample1",
        text: "O Son of Spirit! My first counsel is this: Possess a pure, kindly and radiant heart, that thine may be a sovereignty ancient, imperishable and everlasting.",
        sourceFile: "hidden-words.docx",
        paragraphId: 1,
        author: .bahaullah,
        notes: "This reminds me to focus on inner transformation."
    )
    
    let sample2 = SavedParagraph(
        documentId: "sample2",
        text: "The purpose of religion as revealed from the heaven of God's holy Will is to establish unity and concord amongst the peoples of the world.",
        sourceFile: "tablets-bahaullah.docx",
        paragraphId: 42,
        author: .bahaullah
    )
    
    container.mainContext.insert(sample1)
    container.mainContext.insert(sample2)
    
    return LibraryView()
        .modelContainer(container)
}

#Preview("Empty Library") {
    let config = ModelConfiguration(isStoredInMemoryOnly: true)
    let container = try! ModelContainer(for: SavedParagraph.self, configurations: config)
    
    return LibraryView()
        .modelContainer(container)
}
