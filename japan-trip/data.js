// ============================================================
// EDIT THIS FILE. dashboard.html reads everything from here.
// status values: "idea" | "shortlisted" | "booked" | "confirmed"
// ============================================================
const TRIP = {
  title: "Japan Trip – April",
  travelers: "2 adults + 1 senior (mom) + 1 infant (<1 yr)",
  passport: "Indian",
  startDate: "2027-04-02",    // depart BLR
  endDate: "2027-04-13",      // depart KIX (fixed by user 2026-10-20: late-night flight, Kyoto Airbnb checkout same day)
  notes: "First international trip. Infant: needs own passport + visa. Keep days light, hotel near stations."
};

// Timeline: each block is one bar. days = number of days.
const TIMELINE = [
  { label: "Fly BLR → Tokyo",   days: 1, type: "travel" },
  { label: "Tokyo (5 nights, 3–8 Apr)",  days: 5, type: "city" },
  { label: "Kyoto (5 nights, 8–13 Apr)",  days: 5, type: "city" },
  { label: "Fly KIX → BLR",     days: 1, type: "travel" }
];

// Map points. kind: airport | station | sight | hotel
const PLACES = [
  { name: "Haneda Airport (HND)",  city: "Tokyo", lat: 35.5494, lng: 139.7798, kind: "airport", day: 1 },
  { name: "Ueno Park",             city: "Tokyo", lat: 35.7156, lng: 139.7745, kind: "sight",   day: 1 },
  { name: "Senso-ji, Asakusa",     city: "Tokyo", lat: 35.7148, lng: 139.7967, kind: "sight",   day: 2 },
  { name: "Shinjuku Gyoen",        city: "Tokyo", lat: 35.6852, lng: 139.7100, kind: "sight",   day: 2 },
  { name: "Shibuya Crossing",      city: "Tokyo", lat: 35.6595, lng: 139.7005, kind: "sight",   day: 2 },
  { name: "Chidorigafuchi (blossom, flex)", city: "Tokyo", lat: 35.6918, lng: 139.7448, kind: "sight", day: 3 },
  { name: "Shinjuku Station (Tokyo stay area)", city: "Tokyo", lat: 35.6896, lng: 139.7006, kind: "hotel", day: 0 },
  { name: "Tokyo Station",         city: "Tokyo", lat: 35.6812, lng: 139.7671, kind: "station", day: 4 },
  { name: "Kyoto Station",         city: "Kyoto", lat: 34.9858, lng: 135.7588, kind: "station", day: 4 },
  { name: "Fushimi Inari",         city: "Kyoto", lat: 34.9671, lng: 135.7727, kind: "sight",   day: 5 },
  { name: "Kiyomizu-dera",         city: "Kyoto", lat: 34.9949, lng: 135.7850, kind: "sight",   day: 5 },
  { name: "Gion",                  city: "Kyoto", lat: 35.0037, lng: 135.7756, kind: "sight",   day: 5 },
  { name: "Arashiyama Bamboo",     city: "Kyoto", lat: 35.0170, lng: 135.6713, kind: "sight",   day: 6 },
  { name: "Kinkaku-ji",            city: "Kyoto", lat: 35.0394, lng: 135.7292, kind: "sight",   day: 7 },
  { name: "Nishiki Market",        city: "Kyoto", lat: 35.0050, lng: 135.7647, kind: "sight",   day: 7 },
  { name: "Kansai Airport (KIX)",  city: "Osaka", lat: 34.4320, lng: 135.2304, kind: "airport", day: 8 }
];

// Day-by-day plan (draft, updated 12 Dec 2026). Easy pace: one main outing a day, rest after lunch.
const ITINERARY = [
  { day: "Apr 2 (Fri)",  city: "Bengaluru → Tokyo", morning: "Fly out via Singapore", afternoon: "Singapore layover (change terminal)", evening: "Overnight flight to Haneda" },
  { day: "Apr 3 (Sat) · Carrier",  city: "Tokyo", morning: "Land Haneda early, Keikyu to Shinagawa, leave bags at hotel", afternoon: "Rest; Maxell Aqua Park Shinagawa if everyone is awake", evening: "Check in 15:00, early dinner. Food: Veg onigiri (plum or kelp) · Non-veg: conveyor-belt sushi" },
  { day: "Apr 4 (Sun) · Stroller",  city: "Tokyo", morning: "Senso-ji and Nakamise, Asakusa (before 9:00)", afternoon: "Sumida Park riverside (late blossoms), rest", evening: "Tokyo Skytree deck (open to 22:00, book online). Food: Nakamise sweets, melon pan · Non-veg: tempura bowl or eel" },
  { day: "Apr 5 (Mon) · Carrier + stroller",  city: "Mt Fuji day trip", morning: "Fuji Excursion train from Shinjuku (~1h50). Backup: highway bus from Busta Shinjuku (~2h)", afternoon: "Kawaguchiko: Panoramic Ropeway, lake walk, Oishi Park. Skip Chureito (400 steps)", evening: "Back to Tokyo. Swap with Apr 6 if Fuji forecast is cloudy. Food: Hoto miso noodles without meat · Non-veg: hoto with pork" },
  { day: "Apr 6 (Tue) · Carrier",  city: "Tokyo", morning: "teamLab Planets, Toyosu (timed ticket, ~2–3 h, barefoot; some water knee-deep on adults, wear roll-up trousers). Front baby carrier OK, strollers stay outside. Shin-Toyosu station (JR to Shimbashi, then Yurikamome, ~40 min)", afternoon: "Lunch next door, then rest at hotel", evening: "Optional: Harajuku, or stay in. If clouds move Fuji to today, teamLab moves to Apr 5. Food: Vegan Ramen UZU outside teamLab (needs that day's ticket) · Non-veg: Toyosu Market sushi (~5 min walk)" },
  { day: "Apr 7 (Wed) · Stroller",  city: "Tokyo", morning: "Tokyo Disneyland, weekday", afternoon: "Disneyland, parade", evening: "Leave before fireworks. Pack. Food: Churros, flavored popcorn · Non-veg: smoked turkey leg" },
  { day: "Apr 8 (Thu) · Carrier",  city: "Tokyo → Kyoto", morning: "Nozomi Shinkansen from Shinagawa (~2h10), suitcases with us in a booked big-bag seat. Seat E (right side) for Mt Fuji views", afternoon: "Check in from 15:00", evening: "Nishiki Market, Kamo river walk. Food: Nishiki soy-milk doughnuts, tofu skin, matcha sweets · Non-veg: seafood skewers" },
  { day: "Apr 9 (Fri) · Carrier",  city: "Kyoto", morning: "Fushimi Inari before 9:00 (lower gate tunnels only)", afternoon: "Rest", evening: "Gion and Shirakawa canal walk. Food: Inari sushi, kitsune udon · Non-veg: yakitori" },
  { day: "Apr 10 (Sat) · Carrier", city: "Kyoto", morning: "Arashiyama early: bamboo grove, Tenryu-ji", afternoon: "Togetsukyo bridge, riverside, rest. Option: Sagano Romantic Train (~25 min scenic ride)", evening: "Easy dinner near stay. Food: Shigetsu temple veg lunch at Tenryu-ji (book 2+ days ahead) or simmered tofu · Non-veg: mackerel sushi" },
  { day: "Apr 11 (Sun) · Stroller", city: "Nara day trip", morning: "JR to Nara (~45 min), deer park", afternoon: "Todai-ji Great Buddha Hall (7:30–17:30)", evening: "Back to Kyoto. Food: Warabi mochi · Non-veg: persimmon-leaf sushi" },
  { day: "Apr 12 (Mon) · Carrier", city: "Kyoto", morning: "Kiyomizu-dera early (steep: baby carrier, not stroller)", afternoon: "Sannenzaka down to Yasaka Shrine, Maruyama Park", evening: "Pack, souvenirs. Food: Simmered tofu, matcha parfait · Non-veg: herring soba" },
  { day: "Apr 13 (Tue) · Stroller", city: "Kyoto → Osaka → KIX", morning: "Check out by 11:00, train to Osaka Station, store bags (Crosta, till 20:00)", afternoon: "Osaka Castle park or Dotonbori, early dinner in Umeda", evening: "To Kansai airport by ~20:30 for the late-night flight: Nankai Rapi:t from Namba (~34 min) or Haruka from Osaka/Tennoji. Food: Okonomiyaki without meat · Non-veg: takoyaki, fried skewers" }
];

// Candidates / options for comparison (02-options)
const OPTIONS = [
  { category: "Flight",  name: "JAL nonstop BLR → Tokyo (return from KIX needs open-jaw check)", price: null, notes: "Confidence LOW: JAL showed ~₹88k RT for mid-2026 dates only (direct fetch 403). Get live April 2027 quote.", status: "idea" },
  { category: "Flight",  name: "IndiGo nonstop BLR → Tokyo NRT", price: null, notes: "Confidence LOW: named nonstop by Skyscanner/Kupi. Verify April 2027 operation, bassinet.", status: "idea" },
  { category: "Flight",  name: "Singapore Airlines BLR→SIN→HND/NRT, KIX→SIN→BLR", price: 40000, notes: "Confidence MEDIUM: Goibibo ~₹39,836 one-way (Nov date). Google Flights RT $720–1,450. Ask for ≥2.5h layover.", status: "idea" },
  { category: "Hotel",   name: "Tokyo: Ueno or Shinjuku family room (5 nights, 3–8 Apr)", price: null, notes: "Confidence LOW: no live rates. Candidates: Keio Plaza, Mimaru apartments.", status: "idea" },
  { category: "Hotel",   name: "Kyoto: Mimaru Kyoto Station / Granvia (5 nights, 8–13 Apr)", price: null, notes: "Confidence LOW: Mimaru ¥35–65k/night (undated).", status: "idea" },
  { category: "Transit", name: "Tokyo → Kyoto Nozomi reserved", price: 25000, notes: "3 adults ¥42.5–43.1k ≈ ₹24–27k; infant free on lap (verify). ¥14,170–14,370 per adult (japantrain.net). Book on SmartEX.", status: "idea" },
  { category: "Transit", name: "Kyoto → KIX Haruka express", price: 6000, notes: "3 adults ¥8.5–10.5k ≈ ₹5–6k; infant free on lap (verify). Buy at Kyoto Station JR office.", status: "idea" }
];

// Confirmed bookings only (04-bookings). Put files in that folder, list here.
const BOOKINGS = [
  // Keep refs/names/files OUT of here: this file is published to GitHub. Details live in 04-bookings/README-LOCAL-ONLY.md
  { type: "Hotel", name: "Shinagawa Prince Hotel, Tokyo", dates: "3–8 Apr 2027 (5 nights)", status: "confirmed" },
  { type: "Hotel", name: "Stay SAKURA Kyoto Shijo Karasuma", dates: "8–13 Apr 2027 (5 nights)", status: "confirmed" }
  // { type: "Hotel", name: "...", dates: "...", ref: "ABC123", file: "04-bookings/hotel-tokyo.pdf", status: "confirmed" }
];

// Things with a deadline. date: "YYYY-MM-DD" or null if unknown.
const TODO = [
  { task: "Check passports valid (all 4, infant needs own)", date: null, done: false },
  { task: "Apply Japan tourist visa (all 4 incl. infant)",    date: null, done: false },
  { task: "Fix travel dates (check cherry blossom forecast)", date: null, done: false },
  { task: "Book flights",                                     date: null, done: false },
  { task: "Book hotels (free cancellation)",                  date: null, done: true },
  { task: "Pay Tokyo hotel (MMT) before 27 Mar 2027",         date: "2027-03-27", done: false },
  { task: "Travel insurance",                                 date: null, done: false },
  { task: "Book Shinkansen seats (opens ~1 month before)",    date: null, done: false },
  { task: "Book teamLab Planets timed tickets for 6 Apr (morning slots sell out ~1 month ahead; check if date can change)", date: "2027-03-05", done: false },
  { task: "Pocket WiFi / eSIM",                               date: null, done: false },
  { task: "Book Tokyo Disneyland 1-day tickets for 7 Apr (sale opens 7 Feb, 2 PM Japan / 10:30 AM India)", date: "2027-02-07", done: false },
  { task: "Book Fuji Excursion seats for 5 Apr (opens 5 Mar, 10 AM Japan time; sells out)",      date: "2027-03-05", done: false },
  { task: "Book Shinkansen 8 Apr with oversized-baggage seat (opens ~8 Mar)",                     date: "2027-03-08", done: false },
  { task: "Book Haruka seats for 13 Apr (opens ~13 Mar)",                                          date: "2027-03-13", done: false },
  { task: "Optional: Sagano Romantic Train seats for 10 Apr (opens ~11 Mar, 30 days ahead)",       date: "2027-03-11", done: false }
];

// Budget in INR. Fill planned/actual; null = unknown.
const BUDGET = [
  { cat: "Flights",       planned: null, actual: null },
  { cat: "Hotels",        planned: null, actual: null },
  { cat: "Local transit", planned: null, actual: null },
  { cat: "Food",          planned: null, actual: null },
  { cat: "Activities",    planned: null, actual: null },
  { cat: "Visa/Insurance",planned: null, actual: null },
  { cat: "Buffer",        planned: null, actual: null }
];

// Decisions & things to remember. level: "decision" | "tip" | "warning"
const NOTES = [
  { level: "tip", text: "Optional ideas (not decided): Arima Onsen half day with a private family bath rented by the hour, the best fit. About 1.5 to 2 h each way from Kyoto by train only (JR to Sannomiya, subway to Tanigami, Kobe Electric Railway; about ¥1,830 per adult). Public baths usually don't allow babies in diapers. Hilly town: carrier, not stroller." },
  { level: "tip", text: "Optional idea (not decided): Kamakura and the sea, a day trip from Tokyo. JR Yokosuka Line from Shinagawa, about 1 h, no change, no booking. Best on a weekday, e.g. Tue 6 Apr, but that is also the Fuji backup day. Enoden coast train to Hase, Great Buddha, walk on Yuigahama beach (too cold to swim in April). Buddha and beach are flat (stroller); Hasedera has steps (carrier)." },
  { level: "tip", text: "Optional ideas, poor fit: Minakami (Takaragawa Onsen, Tanigawadake Ropeway, Doai Station) needs a full day from Tokyo, a long bus ride on mountain roads, and Doai has 486 stairs. Beppu (Kannawa steam streets, steam-cooked lunch) is about 4.5 to 5 h each way from Kyoto, too far for this trip." },
  { level: "tip", text: "Food: each evening lists a veg pick, then a non-veg pick. Many broths, batters and sauces use fish stock (dashi), so vegetarians should ask every time. Show staff: Watashi wa bejitarian desu. Niku, sakana, dashi wa taberaremasen (I am vegetarian; I can't eat meat, fish or fish stock)." },
  { level: "tip", text: "Baby carrier or stroller: the day column shows which to take. Carrier for steps, steep lanes, crowds and travel days with suitcases (teamLab Planets, Fushimi Inari, Arashiyama, Kiyomizu-dera); stroller for flat parks and long days (Disneyland, Nara). A light quick-fold stroller helps, since trains and ropeways need it folded." },
  { level: "decision", text: "Decided 12 Dec: Fuji by train, Tokyo Disneyland on a weekday (7 Apr), suitcases carried on the Shinkansen, Osaka afternoon on 13 Apr before the flight." },
  { level: "tip", text: "Scenic options to pick on the day: Shinkansen seat E for Mt Fuji (~40–45 min out of Tokyo); Sagano Romantic Train in Arashiyama (new train from Mar 2027, ¥1,500 adult with seat, mostly closed Wednesdays); Randen tram cherry tunnel between Utano and Narutaki (¥250, may be over by 10 Apr); Nankai Rapi:t from Namba to Kansai airport." },
  { level: "decision", text: "Stay area: Tokyo = 3–8 Apr (5 nights), Kyoto = 8–13 Apr (5 nights, near Kyoto Station). Check-in/out dates fixed by user." },
  { level: "tip",      text: "Shinjuku → Kyoto Station by Shinkansen ≈ 3 h door to door: Shinjuku→Tokyo Station (JR Chuo Rapid) ~15–20 min + ~15–20 min buffer + Nozomi ~2h15–20. Shinkansen does NOT stop at Shinjuku." },
  { level: "tip",      text: "Kyoto Station → Kansai Airport (KIX) by JR Haruka limited express ≈ 75–80 min, direct, no change. Plan to leave Kyoto ≥ 4 h before an international departure (≈ 2.5–3 h before flight at airport + 80 min train + buffer)." },
  { level: "tip",      text: "Nozomi (fastest) is not covered by JR Pass. Hikari ~2h40, Kodama ~3h50." },
  { level: "tip",      text: "Journey timing: 8 Apr hotel→hotel ≈ 3h05–3h40. 13 Apr hotel→KIX check-in ≈ 1h55–2h25, plus 2.5–3 h at airport, so leave hotel ≈ 4h30 before the flight. See trains.html." },
  { level: "tip",      text: "Exact trains: see trains.html. 8 Apr = Chuo Rapid (Shinjuku→Tokyo) then Tokaido Shinkansen Nozomi to Kyoto. 13 Apr = JR Haruka from Kyoto Platform 30 direct to KIX." },
  { level: "warning",  text: "Large suitcases on Shinkansen may need an oversize-baggage reservation; consider takkyubin luggage forwarding Shinjuku hotel → Kyoto hotel." },
  { level: "warning",  text: "Verify before booking: infant fare for Shinkansen and Haruka (JR Central / JR West), exact Haruka timetable for 13 April." }
];

// Flight options tracker. leg: "out" (BLR→Tokyo), "ret" (KIX→BLR) or "rt" (one ticket covering both).
// price = TOTAL INR for 3 adults + 1 infant. null = not priced yet. Pick one per leg on the dashboard.
const FLIGHTS = [
  { id: "sq-out-1", leg: "out", airline: "Singapore Airlines", route: "BLR 11:35 → SIN (3h50 layover) → HND 06:45+1", duration: "15h 40m", price: 157689, was: 172041, source: "Amazon, screenshot 2026-10-19", notes: "Confidence HIGH for quote; date, baggage, refund rules unverified. Compare on singaporeair.com." },
  { id: "sq-ret-1", leg: "ret", airline: "Singapore Airlines", route: "13 Apr: KIX 23:25 → SIN (3h55 layover) → BLR 10:40+1", duration: "14h 45m", price: 126034, was: 138719, source: "Amazon, screenshot 2026-10-19", notes: "Departs 13 Apr (3 days later than the 10 Apr plan). Pax assumed 3A+1I like the outbound; confirm. Late flight: use the day for checkout and Haruka at leisure. Compare on singaporeair.com." },
  { id: "sq-out-scapia", leg: "out", airline: "Singapore Airlines (Scapia)", route: "2 Apr BLR → SIN (3h50 layover) → SQ636 SIN 22:50 → HND 06:45+1 (T3)", duration: "15h 40m", price: 158341, was: 164541, source: "Scapia app, screenshot 2026-10-20", notes: "Same flights as Amazon, ₹652 dearer before rewards (Flat ₹6,000 off already applied). Standard economy, 30 kg bag, cancellation from ₹9,964, date change from ₹1,995. Coins back not shown for this leg (return earns about 0.84% in coin value, so outbound est. about ₹1,330). 4 travellers." },
  { id: "sq-ret-scapia-2325", leg: "ret", airline: "Singapore Airlines (Scapia)", route: "13 Apr: KIX 23:25 → SIN (3h55 layover) → BLR 10:40+1", duration: "14h 45m", price: 126001, was: 132201, source: "Scapia app, screenshot 2026-10-20", notes: "₹33 cheaper than Amazon before rewards; shows 5,280 coins back (5 coins = ₹1, so about ₹1,056; effective about ₹1,24,945; coins only usable on Scapia). Outbound coins not seen. 4 travellers." },
];
