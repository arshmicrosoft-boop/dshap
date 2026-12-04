use thiserror::Error;

/// Result type alias used throughout dshap-core.
pub type Result<T> = std::result::Result<T, DshapCoreError>;

/// All errors produced by the dshap-core engine.
#[derive(Error, Debug)]
pub enum DshapCoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Merkle error: {0}")]
    Merkle(String),

    #[error("KNN error: {0}")]
    Knn(String),

    #[error("Ingestion error: {0}")]
    Ingestion(String),

    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
