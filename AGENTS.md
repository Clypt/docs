# Instructions for agents editing these docs

- Read `README.md` and `style.css` before editing. Reuse the `cl-*` components; don't add new CSS files.
- Navigation and redirects are in `docs.json`. A new page must be added there.
- English only.
- Check facts against the product source, not against older pages. Use the exact English UI strings.
- Never publish internal names (files, flags, storage keys, API paths, hosts), model or data-vendor names the UI doesn't show, or real users' data.
- Don't document features that aren't live.
- Preview with `mint dev` and run `mint broken-links` before committing.
