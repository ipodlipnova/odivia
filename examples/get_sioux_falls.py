"""Fetch the two academic benchmark inputs into a local, ignored folder."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/"
DIGESTS = {
    "SiouxFalls_net.tntp": "ace99b24cec69c273ff0cf3d6d074110177f0cc0ae24b0c7a9f4f4cb5e27635c",
    "SiouxFalls_trips.tntp": "56f9566857f3f66730fd5c4232258d7ee3ac2931a476526331afd062f4958de7",
}


def main():
    print("Transportation Networks for Research · academic use")
    print("https://github.com/bstabler/TransportationNetworks#license")
    folder = Path("data/SiouxFalls")
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in DIGESTS.items():
        dest = folder / name
        if dest.exists():
            data = dest.read_bytes()
        else:
            with urlopen(SOURCE + name, timeout=30) as response:
                data = response.read(1_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(
                f"{name} differs from the tested data. Check the source and local copy."
            )
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write(data)
        print("Verified", dest)


if __name__ == "__main__":
    main()
