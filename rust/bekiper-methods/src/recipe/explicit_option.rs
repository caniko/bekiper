//! A required TOML value with explicit absence.
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Presence<T> {
    None,
    Some(T),
}

pub fn serialize<T: Serialize, S: Serializer>(
    value: &Option<T>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value.as_ref() {
        Some(value) => Presence::Some(value),
        None => Presence::None,
    }
    .serialize(serializer)
}

pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    Ok(match Presence::deserialize(deserializer)? {
        Presence::Some(value) => Some(value),
        Presence::None => None,
    })
}
