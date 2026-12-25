//! Request screening and streaming restoration with no retained Python references.
use litellm_host_python::release_gil;
use litellm_local_presidio::{Entry, RuleIndex, Scanner, Stream};
use pyo3::{exceptions::PyValueError, prelude::*, pybacked::PyBackedStr, types::PyString};

type Alias = (String, String, bool, bool, bool, bool);

/// Private to one response and its authorized mapping.
#[pyclass]
pub(crate) struct PresidioStream(Stream);

#[pymethods]
impl PresidioStream {
    #[new]
    fn new(py: Python<'_>, entries: Vec<Alias>, managed: bool, bare_tail: bool) -> Self {
        release_gil(py, move || {
            let aliases = entries
                .into_iter()
                .map(
                    |(key, original, boundary, possessive, email, phone)| Entry {
                        key,
                        original,
                        boundary,
                        possessive,
                        email,
                        phone,
                    },
                )
                .collect();
            Self(Stream::new(aliases, managed, bare_tail))
        })
    }

    fn feed(
        &mut self,
        py: Python<'_>,
        path: PyBackedStr,
        text: PyBackedStr,
        finish: bool,
    ) -> (String, Option<String>, usize) {
        release_gil(py, || self.0.feed(&path, &text, finish))
    }

    fn denied(&mut self) {
        self.0.denied()
    }

    fn pending(&self) -> Vec<String> {
        self.0.pending()
    }

    fn arguments(&self, py: Python<'_>, text: PyBackedStr) -> String {
        release_gil(py, || self.0.arguments(&text))
    }
}

/// Reusable for both standalone address checks and combined request scans.
#[pyclass(frozen)]
pub(crate) struct PresidioAddressIndex(RuleIndex);

#[pymethods]
impl PresidioAddressIndex {
    #[new]
    fn new(py: Python<'_>, patterns: Vec<String>) -> PyResult<Self> {
        release_gil(py, move || RuleIndex::new(patterns))
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    fn matches(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> Vec<usize> {
        let text = text.to_string_lossy();
        release_gil(py, || self.0.matches(&text))
    }
}

type ScanResult = (
    &'static str,
    bool,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
);

/// Shared immutable rules. Only language flags and candidate IDs cross back to Python.
#[pyclass(frozen)]
pub(crate) struct PresidioScanner(Scanner);

#[pymethods]
impl PresidioScanner {
    #[new]
    fn new(
        py: Python<'_>,
        languages: (Vec<String>, Vec<String>),
        document: String,
        word_class: String,
        groups: Vec<Vec<String>>,
        signals: Vec<String>,
        fallback: Vec<String>,
    ) -> PyResult<Self> {
        release_gil(py, move || {
            Scanner::new(
                languages.0,
                languages.1,
                &document,
                &word_class,
                groups,
                signals,
                fallback,
            )
        })
        .map(Self)
        .map_err(PyValueError::new_err)
    }

    fn language(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> (&'static str, bool) {
        let text = text.to_string_lossy();
        release_gil(py, || self.0.language(&text))
    }

    fn credentials(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> Vec<usize> {
        let text = text.to_string_lossy();
        release_gil(py, || self.0.credentials(&text))
    }

    fn fallback(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> Vec<usize> {
        let text = text.to_string_lossy();
        release_gil(py, || self.0.fallback(&text))
    }

    fn scan(
        &self,
        py: Python<'_>,
        text: &Bound<'_, PyString>,
        addresses: Option<&PresidioAddressIndex>,
        local: bool,
    ) -> ScanResult {
        let text = text.to_string_lossy();
        release_gil(py, || {
            let (lang, german) = self.0.language(&text);
            let hits = addresses.map_or_else(Vec::new, |idx| idx.0.matches(&text));
            let fallback = if local {
                self.0.fallback(&text)
            } else {
                Vec::new()
            };
            (
                lang,
                german,
                hits,
                self.0.credentials(&text),
                self.0.signals(&text),
                fallback,
            )
        })
    }
}

/// Immutable, request-scoped matcher with no references to Python objects.
#[pyclass(frozen)]
pub(crate) struct PresidioTextIndex(litellm_local_presidio::TextIndex);

#[pymethods]
impl PresidioTextIndex {
    #[new]
    fn new(py: Python<'_>, keys: Vec<String>) -> PyResult<Self> {
        if keys.iter().any(String::is_empty) {
            return Err(PyValueError::new_err("Empty search key"));
        }
        release_gil(py, move || litellm_local_presidio::TextIndex::new(&keys))
            .map(Self)
            .map_err(|_| PyValueError::new_err("Search index too large"))
    }

    fn literals(&self, py: Python<'_>, text: PyBackedStr) -> Vec<(usize, usize)> {
        release_gil(py, || self.0.literals(&text))
    }

    fn keywords(&self, py: Python<'_>, text: PyBackedStr) -> Option<Vec<Vec<(usize, usize)>>> {
        release_gil(py, || self.0.keywords(&text))
    }
}
