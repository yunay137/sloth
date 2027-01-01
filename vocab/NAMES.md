# Names pack and on-device contacts

## Pack

`vocab/names-v1.tvocab` is a versioned vocabulary pack, separate from the acoustic model. Refresh the file without an app or model update.

Sources and licences:

- Wikidata structured data, CC0-1.0. Latin spellings come from the Wikidata Names extract at https://names.toolforge.org/ (Sascha Brawer; data CC0-1.0). Native-script labels come from the Wikidata Query Service.
- US Census Bureau 1990 first-name frequency files and 2010 surname counts. These are US Government works in the public domain. The builder reads name and count only. Race and ethnicity columns are not used.

Pruning for phones:

- Census given names: top 280 male and 280 female after the stoplist.
- Census surnames: top 350, plus frequent Indian surnames that appear later in the same public file.
- Wikidata: up to 80 given names and 30 family names per Indian language, and 25 given names per world language.
- Latin names shorter than 4 letters, multi-word labels, and names that are also common English words (`Will`, `May`, `Brown`, …) are dropped.
- Each session loads only the rows for its language. Hindi and Marathi rows use Devanagari output when Wikidata has a label in that script. English rows use Latin capitalisation.

Rebuild:

```bash
python3 vocab/build_names_pack.py
```

Raw downloads stay in `/tmp/sloth-names` and are not committed.

## Contacts API

Contacts never leave the device. The engine does not open the address book, write names to disk, or send them anywhere. The Android app asks for `READ_CONTACTS` only after the user opts in, then passes display names in:

```c
tinyvoice_vocab *v = tinyvoice_vocab_create();
tinyvoice_vocab_load_file(v, "names-v1.tvocab", err, sizeof err);
tinyvoice_vocab_load_file(v, "apps-tech-v1.tvocab", err, sizeof err);
/* Only after the user grants contact permission: */
tinyvoice_vocab_add_contact(v, "Priya Sharma");
tinyvoice_session_set_vocab(session, v);
/* On permission revoke or sign-out: */
tinyvoice_vocab_clear_contacts(v);
tinyvoice_session_set_vocab(session, v);
```

`tinyvoice_vocab_add_contact` boosts the full display name and each token of three or more characters, with boost 1.6. Pack names use boost 0.40. A 20-clip Hindi check showed boost 1.45 moved WER from 6.4% to 8.3%, so the pack default is the lower value. The vocab object is owned by the caller and must outlive the session.

CLI, for measurement only:

```bash
./tinyvoice --model models/en-es-it-pt.tzf --lang en --audio clip.wav \
  --vocab vocab/names-v1.tvocab --vocab vocab/apps-tech-v1.tvocab \
  --contacts /tmp/contacts.txt
```
