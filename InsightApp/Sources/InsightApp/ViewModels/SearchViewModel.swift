import Foundation
import SwiftUI
import Observation

// `SearchMode` now lives in Models/SearchMode.swift, so the retrieval layer can
// use it without importing SwiftUI.

/// Observable view model for the search interface
@MainActor
@Observable
public final class SearchViewModel {
    // MARK: - Published Properties

    public var searchText: String = ""
    public var searchMode: SearchMode = .quote
    public var selectedAuthors: Set<Author> = []
    public var resultCount: Int = 10
    public var results: [ParagraphResult] = []
    public var isLoading: Bool = false
    public var errorMessage: String?
    public var showError: Bool = false

    // MARK: - Private Properties

    private let searchEngine: SemanticSearchEngine

    // MARK: - Computed Properties

    public var isSearchDisabled: Bool {
        searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isLoading
    }

    public var authorFilter: Set<Author>? {
        selectedAuthors.isEmpty ? nil : selectedAuthors
    }

    // MARK: - Initialization

    public init(searchEngine: SemanticSearchEngine) {
        self.searchEngine = searchEngine
    }

    // MARK: - Actions

    /// In-flight search, cancelled when a newer one starts.
    private var searchTask: Task<Void, Never>?

    /// Perform a search with the current query, mode and filters.
    public func search() async {
        searchTask?.cancel()
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return }

        isLoading = true
        errorMessage = nil
        results = []

        do {
            // `searchMode` is now passed through rather than discarded. Both
            // branches of this switch used to produce the same query, so the mode
            // picker had no effect; it now selects the retrieval fusion weights
            // (lexical-heavy for recalling wording, semantic-heavy for free-form
            // reflection).
            results = try await searchEngine.search(
                query: query,
                mode: searchMode,
                limit: resultCount,
                authorFilter: authorFilter
            )
        } catch is CancellationError {
            // Superseded by a newer query; leave the UI to the newer search.
        } catch {
            errorMessage = error.localizedDescription
            showError = true
        }

        isLoading = false
    }

    /// Search after a short pause, cancelling any pending run.
    ///
    /// Retrieval is ~13 ms but query embedding is a Core ML forward pass, so
    /// firing on every keystroke would queue work that is immediately obsolete.
    public func searchDebounced(after delay: Duration = .milliseconds(250)) {
        searchTask?.cancel()
        searchTask = Task { [weak self] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled else { return }
            await self?.search()
        }
    }

    /// Cancel any in-flight or pending search.
    public func cancelSearch() {
        searchTask?.cancel()
        searchTask = nil
    }

    /// Clear the current search
    public func clearSearch() {
        searchText = ""
        results = []
        errorMessage = nil
    }

    /// Reset all filters to defaults
    public func resetFilters() {
        selectedAuthors = []
        resultCount = 10
    }

    /// Toggle selection of an author
    public func toggleAuthor(_ author: Author) {
        if selectedAuthors.contains(author) {
            selectedAuthors.remove(author)
        } else {
            selectedAuthors.insert(author)
        }
    }

    /// Select all authors
    public func selectAllAuthors() {
        selectedAuthors = Set(Author.allCases)
    }

    /// Deselect all authors (show all)
    public func deselectAllAuthors() {
        selectedAuthors = []
    }
}
