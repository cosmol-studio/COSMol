use anyhow::{Context, Result, ensure};
use std::collections::HashSet;

pub mod screening;
pub mod warmup;

pub fn precision(cfg: &toml::Value, cli: Option<&str>) -> Result<cosmol_dock_model::Precision> {
    match (cli, cfg.get("precision")) {
        (Some(mode), _) => mode.parse(),
        (None, Some(mode)) => mode
            .as_str()
            .context("precision must be fp16 or fp32")?
            .parse(),
        (None, None) => Ok(Default::default()),
    }
}

/// Command-line GPU selection takes precedence over the TOML device list.
pub fn gpu_ids(cfg: &toml::Value, gpu: Option<&str>, gpus: Option<&str>) -> Result<Vec<usize>> {
    ensure!(gpu.is_none() || gpus.is_none(), "choose --gpu or --gpus");
    let ids = if let Some(list) = gpus.or(gpu) {
        list.split(',')
            .map(|s| s.trim().parse::<usize>().context("invalid GPU ID"))
            .collect::<Result<Vec<_>>>()?
    } else if let Some(list) = cfg.get("device").and_then(|d| d.get("gpus")) {
        list.as_array()
            .context("device.gpus must be an array")?
            .iter()
            .map(|v| {
                v.as_integer()
                    .and_then(|id| usize::try_from(id).ok())
                    .context("invalid GPU ID")
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![0]
    };
    ensure!(
        !ids.is_empty() && ids.iter().collect::<HashSet<_>>().len() == ids.len(),
        "GPU IDs must be nonempty and unique"
    );
    ensure!(
        ids.iter().all(|&g| g <= u16::MAX as usize),
        "GPU index exceeds device index range"
    );
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_modes() {
        use cosmol_dock_model::Precision;
        let empty = toml::from_str("").unwrap();
        assert!(matches!(precision(&empty, None).unwrap(), Precision::Fp16));
        let cfg = toml::from_str("precision = 'fp32'").unwrap();
        assert!(matches!(precision(&cfg, None).unwrap(), Precision::Fp32));
        assert!(matches!(
            precision(&cfg, Some("fp16")).unwrap(),
            Precision::Fp16
        ));
        assert!(precision(&empty, Some("float16")).is_err());
    }

    #[test]
    fn gpu_selection_preserves_order_and_cli_overrides_config() {
        let cfg = toml::from_str("[device]\ngpus = [3, 1]").unwrap();
        assert_eq!(gpu_ids(&cfg, None, None).unwrap(), [3, 1]);
        assert_eq!(gpu_ids(&cfg, Some("2"), None).unwrap(), [2]);
        assert_eq!(gpu_ids(&cfg, None, Some("4, 0")).unwrap(), [4, 0]);
        assert!(gpu_ids(&cfg, Some("0"), Some("1")).is_err());
        for invalid in ["", "0,0", "-1", "0,", "65536"] {
            assert!(gpu_ids(&cfg, None, Some(invalid)).is_err());
        }
    }
}
