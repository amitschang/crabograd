use std::fmt;

#[derive(Debug, Clone)]
pub struct GradientError(String);

impl GradientError {
    pub(crate) fn new(msg: impl Into<String>) -> Self {
        GradientError(msg.into())
    }
}

impl fmt::Display for GradientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for GradientError {}
