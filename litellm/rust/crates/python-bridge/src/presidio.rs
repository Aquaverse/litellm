//! Request screening and streaming restoration with no retained Python references.
use litellm_host_python::release_gil;
use litellm_local_presidio::{AddressIndex, Entry, Scanner, Stream};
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
pub(crate) struct PresidioAddressIndex(AddressIndex);

#[pymethods]
impl PresidioAddressIndex {
    #[new]
    fn new(py: Python<'_>, patterns: Vec<String>) -> PyResult<Self> {
        release_gil(py, move || AddressIndex::new(patterns))
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    fn matches(&self, py: Python<'_>, text: &Bound<'_, PyString>) -> Vec<usize> {
        let text = text.to_string_lossy();
        release_gil(py, || self.0.matches(&text))
    }
}

/// Shared immutable rules. Only language flags and candidate IDs cross back to Python.
#[pyclass(frozen)]
pub(crate) struct PresidioScanner(Scanner);

#[pymethods]
impl PresidioScanner {
    #[new]
    fn new(
        py: Python<'_>,
        de: Vec<String>,
        en: Vec<String>,
        document: String,
        groups: Vec<Vec<String>>,
    ) -> PyResult<Self> {
        release_gil(py, move || Scanner::new(de, en, &document, groups))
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

    fn scan(
        &self,
        py: Python<'_>,
        text: &Bound<'_, PyString>,
        addresses: Option<&PresidioAddressIndex>,
    ) -> (&'static str, bool, Vec<usize>, Vec<usize>) {
        let text = text.to_string_lossy();
        release_gil(py, || {
            let (lang, german) = self.0.language(&text);
            let hits = addresses.map_or_else(Vec::new, |idx| idx.0.matches(&text));
            (lang, german, hits, self.0.credentials(&text))
        })
    }
}
