import Foundation

/// How the user is searching, which selects the retrieval fusion weights.
///
/// Extracted from `SearchViewModel` so the retrieval layer does not depend on
/// SwiftUI. Until now both cases behaved identically -- the enum existed, no
/// view referenced it, and both branches of the `switch` in
/// `SearchViewModel.search()` passed the query through unchanged. It now
/// selects between two measured weightings in `HybridSearchIndex.Weights`.
public enum SearchMode: String, CaseIterable, Identifiable, Sendable {
    /// The user half-remembers specific wording. Lexical matching dominates,
    /// and an exact phrase match earns a bonus.
    case quote = "Find a Quote"
    /// The user has written free-form personal reflection. BM25 over a long
    /// first-person paragraph is mostly noise, so it is damped and the semantic
    /// arms lead.
    case journal = "Journal Entry"

    public var id: String { rawValue }

    public var icon: String {
        switch self {
        case .quote: return "magnifyingglass"
        case .journal: return "note.text"
        }
    }

    public var placeholder: String {
        switch self {
        case .quote:
            return "e.g., spiritual development, unity of mankind, prayer..."
        case .journal:
            return "e.g., I'm struggling with patience today, or I feel grateful for..."
        }
    }

    /// Short explanation for the mode picker, so the choice is not opaque.
    public var explanation: String {
        switch self {
        case .quote:
            return "Favours exact wording and names"
        case .journal:
            return "Favours meaning over wording"
        }
    }
}
