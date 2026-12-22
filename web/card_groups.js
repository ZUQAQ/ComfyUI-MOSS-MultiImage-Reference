export const MAX_GROUP_NAME = 32;

export function cleanGroupName(value) {
    return String(value ?? "").trim().slice(0, MAX_GROUP_NAME);
}

export function cardGroup(card) {
    return cleanGroupName(card?.group);
}

export function groupCards(cards) {
    const sorted = [...cards].sort((a, b) => (a?.slot ?? 0) - (b?.slot ?? 0));
    const buckets = new Map();
    for (const card of sorted) {
        const name = cardGroup(card);
        if (!buckets.has(name)) buckets.set(name, []);
        buckets.get(name).push(card);
    }
    const groups = [];
    for (const [name, items] of buckets) {
        if (name) groups.push({ name, cards: items });
    }
    return { groups, ungrouped: buckets.get("") || [] };
}

export function groupNames(cards) {
    return groupCards(cards).groups.map((group) => group.name);
}
