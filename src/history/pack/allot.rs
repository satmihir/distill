//! Divide a bounded reading budget among ranked turns.

/// A turn's position in the ranking and its allocated text budget.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Grant {
    /// The position of the turn in the ranking.
    pub(crate) index: usize,
    /// The maximum number of tokens to show from the turn.
    pub(crate) tokens: usize,
}

// A substantial excerpt makes a long result useful, rather than just a fragment.
pub(crate) const MIN_EXCERPT: usize = 150;
// Avoid spending a hit on a fragment too small to read.
const MIN_FRAGMENT: usize = 40;
// Reserve room for several ranked results before expanding any one long result.
const SHARES: usize = 8;

/// Allocate room to ranked turns, preferring whole short turns and useful excerpts.
pub(crate) fn allot(costs: &[usize], hits: usize, room: usize) -> Vec<Grant> {
    allocate(costs, hits, room, false)
}

/// Allocate room for structured work, retaining excerpts across ranked turns.
pub(crate) fn allot_work(costs: &[usize], hits: usize, room: usize) -> Vec<Grant> {
    allocate(costs, hits, room, true)
}

fn allocate(costs: &[usize], hits: usize, room: usize, work: bool) -> Vec<Grant> {
    if hits == 0 || room == 0 {
        return Vec::new();
    }
    if !work && hits > room / MIN_EXCERPT {
        return whole_first(costs, hits, room);
    }
    fill(
        costs,
        hits,
        room,
        (room / hits.min(SHARES)).max(MIN_EXCERPT),
    )
}

/// Allocate room to the turns around hits, an equal share for each before any grows.
pub(crate) fn allot_near(costs: &[usize], room: usize) -> Vec<Grant> {
    if costs.is_empty() || room == 0 {
        return Vec::new();
    }
    fill(
        costs,
        costs.len(),
        room,
        (room / costs.len()).max(MIN_EXCERPT),
    )
}

fn fill(costs: &[usize], hits: usize, room: usize, cap: usize) -> Vec<Grant> {
    let mut remaining = room;
    let mut grants = Vec::new();
    for (index, &cost) in costs.iter().enumerate() {
        if grants.len() == hits || remaining == 0 {
            break;
        }
        if cost == 0 {
            continue;
        }
        let wanted = cost.min(cap);
        if wanted <= remaining {
            grants.push(Grant {
                index,
                tokens: wanted,
            });
            remaining -= wanted;
        } else if grants.is_empty() {
            // Even a tiny room should return the best available result.
            grants.push(Grant {
                index,
                tokens: remaining,
            });
            remaining = 0;
        }
    }

    // Equalize the extra room given to excerpts, returning unused shares when
    // shorter excerpts become whole. Sorting deficits avoids repeated scans.
    if remaining > 0 {
        let mut deficits: Vec<usize> = grants
            .iter()
            .filter_map(|grant| {
                let deficit = costs[grant.index] - grant.tokens;
                (deficit > 0).then_some(deficit)
            })
            .collect();
        deficits.sort_unstable();
        let mut level = 0usize;
        let mut active = deficits.len();
        for deficit in deficits {
            let step = deficit - level;
            if step > remaining / active {
                break;
            }
            remaining -= step * active;
            level = deficit;
            active -= 1;
        }
        let extra = if active == 0 { 0 } else { remaining / active };
        let threshold = level.saturating_add(extra);
        for grant in &mut grants {
            let added = (costs[grant.index] - grant.tokens).min(threshold);
            grant.tokens += added;
        }
        // The remainder is smaller than the number of still-cut results.
        if active > 0 {
            let mut remainder = remaining % active;
            for grant in &mut grants {
                if remainder == 0 {
                    break;
                }
                if grant.tokens < costs[grant.index] {
                    grant.tokens += 1;
                    remainder -= 1;
                }
            }
        }
    }
    grants
}

// With many available hits, whole turns preserve evidence that fragments cannot.
fn whole_first(costs: &[usize], hits: usize, room: usize) -> Vec<Grant> {
    let mut remaining = room;
    let mut grants = Vec::new();
    let limit = (room / 2).max(MIN_EXCERPT);
    let mut total = 0usize;
    let mut count = 0usize;
    let all_fit = costs.iter().filter(|&&cost| cost > 0).all(|&cost| {
        count += 1;
        if count > hits || cost > room - total {
            false
        } else {
            total += cost;
            true
        }
    });
    if all_fit {
        return costs
            .iter()
            .enumerate()
            .filter_map(|(index, &cost)| {
                (cost > 0).then_some(Grant {
                    index,
                    tokens: cost,
                })
            })
            .collect();
    }
    let first = costs.iter().position(|&cost| cost > 0);
    if let Some(index) = first.filter(|&index| costs[index] > limit) {
        let tokens = costs[index].min((room / 4).max(MIN_EXCERPT)).min(room);
        grants.push(Grant { index, tokens });
        remaining -= tokens;
    }
    for (index, &cost) in costs.iter().enumerate() {
        if grants.len() == hits || remaining == 0 {
            break;
        }
        if Some(index) == first && !grants.is_empty() {
            continue;
        }
        if cost != 0 && cost <= remaining && cost <= limit {
            grants.push(Grant {
                index,
                tokens: cost,
            });
            remaining -= cost;
        }
    }
    // Grow the reserved top result before spending the remainder on another excerpt.
    if let Some(grant) = grants.first_mut() {
        let added = (costs[grant.index] - grant.tokens).min(remaining);
        grant.tokens += added;
        remaining -= added;
    }
    // Use spare room for longer candidates without displacing any whole turn.
    if (remaining >= MIN_FRAGMENT || grants.is_empty()) && remaining > 0 && grants.len() < hits {
        let mut selected = 0;
        for (index, &cost) in costs.iter().enumerate() {
            if selected < grants.len() && grants[selected].index == index {
                selected += 1;
            } else if cost != 0 {
                grants.push(Grant {
                    index,
                    tokens: cost.min(remaining),
                });
                break;
            }
        }
    }
    grants.sort_unstable_by_key(|grant| grant.index);
    grants
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_shares_room_and_reclaims_short_shares() {
        assert_eq!(
            allot(&[1000, 100, 2000, 2000], 4, 2000),
            vec![
                Grant {
                    index: 0,
                    tokens: 634
                },
                Grant {
                    index: 1,
                    tokens: 100
                },
                Grant {
                    index: 2,
                    tokens: 633
                },
                Grant {
                    index: 3,
                    tokens: 633
                },
            ]
        );
        let grants = allot(&[5000; 8], 8, 4000);
        assert_eq!(grants.len(), 8);
        assert!(grants.iter().all(|g| g.tokens == 500));
    }

    #[test]
    fn chats_skip_turns_that_do_not_fit_and_keep_short_ones_whole() {
        assert_eq!(
            allot(&[10000, 120, 130, 100, 50], usize::MAX, 500),
            vec![
                Grant {
                    index: 0,
                    tokens: 150
                },
                Grant {
                    index: 1,
                    tokens: 120
                },
                Grant {
                    index: 2,
                    tokens: 130
                },
                Grant {
                    index: 3,
                    tokens: 100
                },
            ]
        );
        assert_eq!(
            allot(&[200, 200, 20], usize::MAX, 100),
            vec![Grant {
                index: 0,
                tokens: 100
            }]
        );
        assert_eq!(
            allot(&[80, 200, 20], usize::MAX, 100),
            vec![
                Grant {
                    index: 0,
                    tokens: 80
                },
                Grant {
                    index: 2,
                    tokens: 20
                }
            ]
        );
    }

    #[test]
    fn unbounded_hits_favor_whole_and_keep_spare_excerpt() {
        assert_eq!(
            allot(&[700, 160, 180, 40], usize::MAX, 500),
            vec![
                Grant {
                    index: 0,
                    tokens: 160
                },
                Grant {
                    index: 1,
                    tokens: 160
                },
                Grant {
                    index: 2,
                    tokens: 180
                },
            ]
        );
        assert_eq!(
            allot(&[300, 100], usize::MAX, 500),
            vec![
                Grant {
                    index: 0,
                    tokens: 300
                },
                Grant {
                    index: 1,
                    tokens: 100
                },
            ]
        );
        let work = allot(&[5000; 8], 8, 4000);
        assert_eq!(work.len(), 8);
        assert!(work.iter().all(|grant| grant.tokens >= 150));
    }

    #[test]
    fn reserves_top_long_turn_and_avoids_tiny_fragments() {
        let mut costs = vec![3000];
        costs.extend(std::iter::repeat(40).take(500));
        for room in [500, 4000] {
            let grants = allot(&costs, usize::MAX, room);
            assert_eq!(grants[0].index, 0);
            assert!(grants[0].tokens >= (room / 4).max(MIN_EXCERPT));
            assert!(grants.iter().map(|g| g.tokens).sum::<usize>() <= room);
            assert!(grants.windows(2).all(|pair| pair[0].index < pair[1].index));
            assert!(grants.iter().all(|g| g.tokens <= costs[g.index]
                && (g.tokens == costs[g.index] || g.tokens >= MIN_FRAGMENT)));
        }
        let grants = allot(&[80, 1000], usize::MAX, 100);
        assert_eq!(
            grants,
            vec![Grant {
                index: 0,
                tokens: 80
            }]
        );
        assert_eq!(
            allot(&[1000], usize::MAX, 10),
            vec![Grant {
                index: 0,
                tokens: 10
            }]
        );
        let grants = allot(&[300, 100, 50], usize::MAX, 500);
        assert_eq!(
            grants.iter().map(|g| g.tokens).collect::<Vec<_>>(),
            [300, 100, 50]
        );
    }

    #[test]
    fn ample_room_and_extreme_values() {
        assert_eq!(
            allot(&[0, 100, 200, 300], usize::MAX, usize::MAX),
            vec![
                Grant {
                    index: 1,
                    tokens: 100
                },
                Grant {
                    index: 2,
                    tokens: 200
                },
                Grant {
                    index: 3,
                    tokens: 300
                }
            ]
        );
        assert!(allot(&[10], 0, usize::MAX).is_empty());
        assert!(allot(&[10], usize::MAX, 0).is_empty());
        assert_eq!(
            allot(&[usize::MAX], usize::MAX, usize::MAX),
            vec![Grant {
                index: 0,
                tokens: usize::MAX
            }]
        );
    }

    #[test]
    fn hard_bounds_hold_for_many_combinations() {
        let costs = [0, 1, 149, 150, 151, 500, usize::MAX, 2, 1000];
        for hits in [0, 1, 2, 8, usize::MAX] {
            for room in [0, 1, 149, 150, 151, 500, 4000, usize::MAX] {
                let grants = allot(&costs, hits, room);
                assert!(grants.len() <= hits);
                let mut left = room;
                let mut previous = None;
                for grant in grants {
                    assert!(previous.map_or(true, |p| p < grant.index));
                    assert!(grant.tokens > 0 && grant.tokens <= costs[grant.index]);
                    left = left.checked_sub(grant.tokens).unwrap();
                    previous = Some(grant.index);
                }
            }
        }
    }
}
