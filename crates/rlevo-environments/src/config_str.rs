//! The one parser behind the [`FromStr`] of every grid and bandit config.
//!
//! A config string is a comma-separated list of fields. A field is
//! either `key=value` or a bare value, and the two forms may be mixed:
//! `"9,seed=1,100"` is `size=9`, `seed=1`, `max_steps=100` for a config
//! whose positional order is `size, max_steps, seed`.
//!
//! Each config supplies only its positional order and one function that
//! applies a named field. A grid config takes every field by position; a
//! bandit config takes only `max_steps`, so `"500"` and `"500,seed=7"` parse
//! and `"500,7"` does not. Splitting, slot counting and the
//! field-given-twice rule live here, once, so they cannot drift apart
//! between the environments.

use std::fmt::Display;
use std::str::FromStr;

/// Splits `s` on commas and passes each field to `apply` as `(key, value)`,
/// both trimmed.
///
/// - A `key=value` field is passed as written. It takes no positional slot.
/// - A bare value fills the next positional slot, so it is passed as
///   `(positional[slot], value)`. Only bare fields advance the slot.
/// - An empty field also takes a positional slot and assigns nothing, so
///   `"9,,7"` keeps the default for the second field. Past the last slot an
///   empty field is ignored, so a trailing comma is harmless.
///
/// # Errors
///
/// - Whatever `apply` returns, for an unknown key or a value that does not
///   parse.
/// - A bare value past the last positional slot.
/// - A field given twice, by key or by position, which would otherwise
///   overwrite the first silently.
pub(crate) fn parse_fields(
    s: &str,
    positional: &[&str],
    mut apply: impl FnMut(&str, &str) -> Result<(), String>,
) -> Result<(), String> {
    let mut assigned: Vec<&str> = Vec::with_capacity(positional.len());
    let mut slot = 0;
    for raw in s.split(',').map(str::trim) {
        let (key, value) = if let Some((key, value)) = raw.split_once('=') {
            (key.trim(), value.trim())
        } else {
            let next = positional.get(slot).copied();
            slot += 1;
            if raw.is_empty() {
                continue;
            }
            let key = next.ok_or_else(|| format!("unexpected positional value `{raw}`"))?;
            (key, raw)
        };
        apply(key, value)?;
        if assigned.contains(&key) {
            return Err(format!("field `{key}` is given twice"));
        }
        assigned.push(key);
    }
    Ok(())
}

/// Parses one field's value, prefixing a parse error with the field's key.
///
/// # Errors
///
/// `"{key}: {error}"` when `value` does not parse as `T`.
pub(crate) fn parse_value<T>(key: &str, value: &str) -> Result<T, String>
where
    T: FromStr,
    T::Err: Display,
{
    value.parse().map_err(|e| format!("{key}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORDER: &[&str] = &["size", "max_steps", "seed"];

    /// Collects what [`parse_fields`] hands to `apply`, in order.
    fn fields(s: &str) -> Result<Vec<(String, String)>, String> {
        let mut out = Vec::new();
        parse_fields(s, ORDER, |key, value| {
            if !ORDER.contains(&key) {
                return Err(format!("unknown key `{key}`"));
            }
            out.push((key.to_owned(), value.to_owned()));
            Ok(())
        })?;
        Ok(out)
    }

    fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
        expected
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    #[test]
    fn positional_fields_fill_slots_in_order() {
        assert_eq!(
            fields("9, 324 ,0").unwrap(),
            pairs(&[("size", "9"), ("max_steps", "324"), ("seed", "0")])
        );
    }

    #[test]
    fn keyed_fields_pass_through_in_any_order() {
        assert_eq!(
            fields("seed = 3,size=9").unwrap(),
            pairs(&[("seed", "3"), ("size", "9")])
        );
    }

    /// A keyed field takes no slot: the bare value after `seed=1` is the
    /// second positional field, `max_steps`, not the third.
    #[test]
    fn keyed_field_takes_no_positional_slot() {
        assert_eq!(
            fields("9,seed=1,100").unwrap(),
            pairs(&[("size", "9"), ("seed", "1"), ("max_steps", "100")])
        );
        assert_eq!(
            fields("seed=1,9").unwrap(),
            pairs(&[("seed", "1"), ("size", "9")])
        );
    }

    #[test]
    fn empty_field_holds_a_slot_and_assigns_nothing() {
        assert_eq!(
            fields("9,,7").unwrap(),
            pairs(&[("size", "9"), ("seed", "7")])
        );
        assert_eq!(fields("").unwrap(), pairs(&[]));
        assert_eq!(
            fields("9,324,0,").unwrap(),
            pairs(&[("size", "9"), ("max_steps", "324"), ("seed", "0")])
        );
    }

    #[test]
    fn field_given_twice_is_rejected() {
        for s in [
            "seed=1,seed=2",
            "9,size=9",
            "size=9,9",
            "9,100,seed=1,4",
            // `4` fills the second slot, `max_steps`, already given by key.
            "max_steps=50,9,4",
        ] {
            let err = fields(s).unwrap_err();
            assert!(err.contains("given twice"), "{s:?} gave {err}");
        }
        assert!(fields("9,seed=1,100,4").unwrap_err().contains("`seed`"));
    }

    #[test]
    fn bare_value_past_the_last_slot_is_rejected() {
        let err = fields("9,324,0,5").unwrap_err();
        assert!(err.contains("unexpected positional value `5`"), "{err}");
    }

    #[test]
    fn apply_error_is_returned() {
        assert_eq!(fields("wat=5").unwrap_err(), "unknown key `wat`");
    }

    /// Every grid config reads its positional form, its keyed form, and a
    /// mix with a keyed field between bare ones, to one value. The values are
    /// chosen to differ from each field's default, so a field set from the
    /// wrong slot or left unset fails the comparison.
    #[test]
    fn every_grid_config_reads_positional_keyed_and_mixed_alike() {
        use crate::grids::{
            crossing::CrossingConfig, dist_shift::DistShiftConfig, door_key::DoorKeyConfig,
            dynamic_obstacles::DynamicObstaclesConfig, empty::EmptyConfig,
            four_rooms::FourRoomsConfig, go_to_door::GoToDoorConfig, lava_gap::LavaGapConfig,
            memory::MemoryConfig, multi_room::MultiRoomConfig, unlock::UnlockConfig,
            unlock_pickup::UnlockPickupConfig,
        };
        use std::fmt::Debug;

        fn alike<C>(positional: &str, keyed: &str, mixed: &str)
        where
            C: FromStr<Err = String> + PartialEq + Debug,
        {
            let parse = |s: &str| s.parse::<C>().unwrap_or_else(|e| panic!("{s:?}: {e}"));
            let expected = parse(positional);
            assert_eq!(parse(keyed), expected, "{keyed:?}");
            assert_eq!(parse(mixed), expected, "{mixed:?}");
        }

        // The eight configs whose fields are `size, max_steps, seed`.
        macro_rules! sms {
            ($c:ty, $size:literal) => {
                alike::<$c>(
                    concat!($size, ",50,3"),
                    concat!("size=", $size, ",max_steps=50,seed=3"),
                    concat!($size, ",seed=3,50"),
                )
            };
        }
        sms!(EmptyConfig, "6");
        sms!(DoorKeyConfig, "8");
        sms!(FourRoomsConfig, "13");
        sms!(UnlockConfig, "6");
        sms!(UnlockPickupConfig, "9");
        sms!(LavaGapConfig, "7");
        sms!(GoToDoorConfig, "7");
        sms!(MemoryConfig, "13");

        alike::<DistShiftConfig>(
            "two,50,3",
            "variant=two,max_steps=50,seed=3",
            "two,seed=3,50",
        );
        alike::<CrossingConfig>(
            "9,50,3,wall",
            "size=9,max_steps=50,seed=3,kind=wall",
            "9,kind=wall,50,3",
        );
        alike::<DynamicObstaclesConfig>(
            "8,2,50,3",
            "size=8,num_obstacles=2,max_steps=50,seed=3",
            "8,seed=3,2,50",
        );
        alike::<MultiRoomConfig>(
            "3,5,6,50,3",
            "num_rooms=3,room_width=5,height=6,max_steps=50,seed=3",
            "3,seed=3,5,6,50",
        );
    }

    #[test]
    fn parse_value_names_the_key() {
        assert_eq!(parse_value::<usize>("size", "9"), Ok(9));
        let err = parse_value::<usize>("size", "nine").unwrap_err();
        assert!(err.starts_with("size: "), "{err}");
    }
}
