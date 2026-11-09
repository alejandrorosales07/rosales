# Desktop 0.24.1

Fixed the reproduced Qt startup/reparenting segmentation fault by mapping only to the actual widget window ancestor. Added persistent local native-crash logs, an Open diagnostic logs action, and a startup check that blocks loading an older duplicate module. Updated quick-start instructions and atomically published complete, verified packages.

Processing remains 0.24.0. All backend resources, its wheel and the native viewer are unchanged. No analysis feature, mask, threshold, inference option or smoothing policy changed.

The old method segfaults under native Qt 5.15.2; the fixed method passes 500 attachment/resize cycles. Native Windows/Slicer execution remains untested here. See TESTING.md.
