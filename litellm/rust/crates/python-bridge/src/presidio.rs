//! Stream-local text restoration with no retained Python references.
use litellm_host_python::release_gil;
use litellm_local_presidio::{Entry, Stream};
use pyo3::{prelude::*, pybacked::PyBackedStr};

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
