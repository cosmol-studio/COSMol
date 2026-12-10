use cosmol_dock_model::fused::{pipeline_allowed, rows_for_shared_limit};
#[test]
fn turing_and_ampere_select_compatible_paths() {
    assert_eq!(rows_for_shared_limit(64 * 1024, None), 16);
    assert_eq!(rows_for_shared_limit(164 * 1024, None), 32);
    assert_eq!(rows_for_shared_limit(164 * 1024, Some(16)), 16);
    assert!(!pipeline_allowed(true, true, false, 64 * 1024));
    assert!(!pipeline_allowed(true, false, true, 164 * 1024));
    assert!(!pipeline_allowed(true, true, true, 48 * 1024));
    assert!(pipeline_allowed(true, true, true, 164 * 1024));
    assert!(!pipeline_allowed(false, true, true, 164 * 1024));
}

#[test]
fn dense_edge_tiles_fit_t4_and_a100_shared_memory() {
    use cosmol_dock_model::fused::tiled::rows_for_limit;
    assert_eq!(rows_for_limit(64 * 1024, None), 32);
    assert_eq!(rows_for_limit(164 * 1024, None), 64);
    assert_eq!(rows_for_limit(48 * 1024, Some(64)), 32);
    assert_eq!(rows_for_limit(164 * 1024, Some(16)), 16);
}
