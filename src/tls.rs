//! TLS on the engine's port: a certificate and its key from PEM files (`--tls-cert`, `--tls-key`), read again when
//! the files change, so a renewed certificate needs no restart.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use tokio_rustls::TlsAcceptor;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio_rustls::rustls::{ServerConfig, crypto::aws_lc_rs, version};

/// When each file was last written.
type Stamp = [Option<SystemTime>; 2];

pub struct Tls {
    cert: PathBuf,
    key: PathBuf,
    /// what the files gave, and their stamp when they were last read
    now: Mutex<(Arc<ServerConfig>, Stamp)>,
}

impl std::fmt::Debug for Tls {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Tls({})", self.cert.display())
    }
}

fn stamp(cert: &Path, key: &Path) -> Stamp {
    [cert, key].map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
}

fn load(cert: &Path, key: &Path) -> Result<Arc<ServerConfig>, String> {
    let certs = CertificateDer::pem_file_iter(cert)
        .and_then(|i| i.collect::<Result<Vec<_>, _>>())
        .map_err(|e| format!("reading the TLS certificate {}: {e}", cert.display()))?;
    if certs.is_empty() {
        return Err(format!("no certificate in {}", cert.display()));
    }
    let k = PrivateKeyDer::from_pem_file(key).map_err(|e| format!("reading the TLS key {}: {e}", key.display()))?;
    ServerConfig::builder_with_provider(Arc::new(aws_lc_rs::default_provider()))
        .with_protocol_versions(&[&version::TLS13, &version::TLS12])
        .and_then(|b| b.with_no_client_auth().with_single_cert(certs, k))
        .map(Arc::new)
        .map_err(|e| format!("the TLS certificate {} and key {}: {e}", cert.display(), key.display()))
}

impl Tls {
    pub fn open(cert: PathBuf, key: PathBuf) -> Result<Tls, String> {
        let s = stamp(&cert, &key);
        let c = load(&cert, &key)?;
        Ok(Tls {
            cert,
            key,
            now: Mutex::new((c, s)),
        })
    }

    /// For the next connection: with the files as they are now, or, when they cannot be read (one of the two just
    /// replaced), as they last could.
    pub fn acceptor(&self) -> TlsAcceptor {
        let mut now = self.now.lock().unwrap();
        let s = stamp(&self.cert, &self.key);
        if s != now.1 {
            now.1 = s;
            match load(&self.cert, &self.key) {
                Ok(c) => {
                    now.0 = c;
                    crate::elog!("pixelago-server: the TLS certificate was read again");
                }
                Err(e) => crate::elog_error!("pixelago-server: {e}; the last certificate stays in use"),
            }
        }
        TlsAcceptor::from(now.0.clone())
    }
}
