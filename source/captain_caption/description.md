Creates English captions for every video and burns them into the picture. The spoken language is detected automatically and translated to English when needed. Everything runs on the CPU.

- The video keeps its name, extension and container, and is replaced only after the result was checked.
- Finished files are marked and never captioned twice.
- Models are downloaded once (about 5 GB in total) and kept in Unmanic's config folder.
- Burning in is optional: choose a subtitle track or only an `.srt` file instead.
- Results replace the source, or go to an output folder of your choice.
- **Burning in is permanent.** Test on copies first.

**Only H.265 files?** Enter `h265` in *Only process these video codecs*. For filters by folder, size or resolution, enable the official filter plugins and place them **above** this one in the library's *Library Management - File test* flow, with their "add all matching files" options off.
