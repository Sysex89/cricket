#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    Queued,
    /// `failed` attempts came before this one.
    Running { failed: u32 },
    Failed { attempts: u32, reason: String },
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub id: u64,
    pub payload: String,
    pub status: Status,
}
