Shared Text Storage
===================

Singleton shared text storage ("SAN for text") for EntityManager instances.

Layout on disk (root = <cache_path>/shared_text_storage/):

    <root>/
        chunks/
            ab/abcdef...cdef            # content-addressed chunk (raw bytes)
            ...
        groups/
            7e/c11f07.../                # first 2 hex chars / full hash
                manifest.json            # { subgroup -> manifest entry }
        tmp/                             # atomic write staging

Each `manifest.json` maps subgroup_name -> {
    "chunks": ["<sha256>", ...],         # ordered chunk ids
    "size":   <int>,                     # total payload bytes
    "n_items": <int>,                    # number of top-level keys
    "mtime":  <float>,
    "version": 1,
}

Reading does NOT need the class: read manifest.json, concatenate chunks
in order, json.loads() the result. That is the "accessible without the
shared text storage" requirement.

Deduplication:
  * Strings are interned in RAM (sys.intern) and re-interned on read.
  * Keys are interned.
  * Chunks are content-addressed (sha256) and written once; identical
    payload chunks across groups/subgroups share the same file.
  * Within a single process, the decoded dict is also kept in a bounded
    LRU so repeated reads are zero-cost.
