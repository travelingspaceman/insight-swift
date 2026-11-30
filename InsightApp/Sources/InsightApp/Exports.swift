// Public exports for the InsightApp module
// This file makes the main types available when importing the module

@_exported import struct Foundation.URL
@_exported import struct Foundation.Data

// Re-export key types for consumers of this package
// (InsightVectorStore is gone: the corpus is now a read-only bundled artifact
//  read by HybridSearchIndex, not a SwiftData store.)
public typealias InsightSearchEngine = SemanticSearchEngine
public typealias InsightEmbeddingService = EmbeddingService
