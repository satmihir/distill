//! Framing and accidental-damage checks for log records.

const MARK: &[u8; 4] = b"ROW!";

/// The size in bytes of a record's frame header.
pub(super) const FRAME: usize = 28;

// FNV-1a detects accidental damage, not malicious tampering.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

/// Prefix a payload with its length and checksums.
pub(super) fn frame(payload: &[u8]) -> Vec<u8> {
    let len = (payload.len() as u64).to_le_bytes();
    let mut out = Vec::with_capacity(FRAME + payload.len());
    out.extend_from_slice(MARK);
    out.extend_from_slice(&len);
    out.extend_from_slice(&checksum(&len).to_le_bytes());
    out.extend_from_slice(&checksum(payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Return the total frame length if the marker and length checksum are valid.
pub(super) fn header_length(data: &[u8]) -> Option<usize> {
    if data.len() < FRAME || &data[..4] != MARK {
        return None;
    }
    let lenbytes: [u8; 8] = data[4..12].try_into().ok()?;
    if checksum(&lenbytes) != u64::from_le_bytes(data[12..20].try_into().ok()?) {
        return None;
    }
    FRAME.checked_add(usize::try_from(u64::from_le_bytes(lenbytes)).ok()?)
}

/// Return a complete frame's length if both checksums match.
pub(super) fn valid_frame(data: &[u8]) -> Option<usize> {
    let end = header_length(data)?;
    if end > data.len()
        || checksum(&data[FRAME..end]) != u64::from_le_bytes(data[20..28].try_into().ok()?)
    {
        return None;
    }
    Some(end)
}

/// Detect a valid later frame after a damaged record.
pub(super) fn later_frame(data: &[u8]) -> bool {
    data.windows(4)
        .enumerate()
        .any(|(i, w)| i > 0 && w == MARK && valid_frame(&data[i..]).is_some())
}
