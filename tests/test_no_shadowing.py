import site
import sysconfig
from pathlib import Path

import cryptography
import cryptography.hazmat.primitives.ciphers.aead


def test_cryptography_import_resolves_to_site_packages() -> None:
    package_file = Path(cryptography.__file__).resolve()
    site_package_paths = {
        Path(sysconfig.get_path(name)).resolve()
        for name in ("purelib", "platlib")
        if sysconfig.get_path(name)
    }
    site_package_paths.update(
        Path(path).resolve() for path in site.getsitepackages()
    )
    user_site = site.getusersitepackages()
    if user_site:
        site_package_paths.add(Path(user_site).resolve())

    assert any(path in package_file.parents for path in site_package_paths)
