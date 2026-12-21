// The thread's renderer (coderunner/server/web/app/render.js) against a minimal stand-in for the page's DOM.
import assert from "node:assert/strict";

class Node_ {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.childNodes = []; this.className = ""; this.attrs = {}; this._text = null; this.dataset = {}; }
  addEventListener(type, fn) { this.listeners = {...this.listeners, [type]: fn}; }
  appendChild(child) { this.childNodes.push(child); return child; }
  append(...kids) { for (const kid of kids) this.appendChild(kid); }
  get classList() { const self = this; return {add(name) { self.className = (self.className + " " + name).trim(); }}; }
  set textContent(value) { this.childNodes = [{text: String(value)}]; }
  get textContent() { return this.childNodes.map((c) => c.text !== undefined ? c.text : c.textContent).join(""); }
  set innerHTML(value) { throw new Error("the renderer never sets HTML"); }
  all(test, found = []) { for (const c of this.childNodes) if (c.tagName) { if (test(c)) found.push(c); c.all(test, found); } return found; }
}
const opened = [];
globalThis.document = {dispatchEvent: (event) => opened.push([event.type, event.detail]), createElement: (tag) => new Node_(tag), createTextNode: (text) => ({text: String(text), get textContent() { return this.text; }, set textContent(v) { this.text = String(v); }})};
const {messages, markdown, itemCards, inline, el, answer, setHost, onMac, thisMachine, yourMachine, hostBrowser} =
  await import(process.argv[2]);
const tag = (name) => (n) => n.tagName === name.toUpperCase();

// Two short paragraphs are two messages; a long text stays one.
const two = messages("Amazon is cheaper at **₹50,999**.\n\nYour pincode may change the price.");
assert.equal(two.length, 2);
assert.ok(two.every((m) => m.className.startsWith("say")));
assert.equal(two[0].textContent, "Amazon is cheaper at ₹50,999.");
assert.equal(messages("a\n\nb\n\nc\n\nd\n\ne").length, 1);

// A table is a block of its own between the messages; four columns or more become cards, a row each.
const mixed = messages("Here they are.\n\n| Site | Price |\n|---|---|\n| A | ₹1 |\n| B | ₹2 |\n\nA is cheaper.");
assert.deepEqual(mixed.map((m) => m.className.split(" ")[0]), ["say", "md-table-wrap", "say"]);
const wide = messages("| Site | Price | Seller | Link |\n|---|---|---|---|\n| A | ₹1 | S | https://a.example/x |");
assert.equal(wide[0].className.split(" ")[0], "md-cards");
assert.equal(wide[0].all((n) => n.className === "md-card").length, 1);

// A named link is the name with a mark for its site; the address is only ever the link's own.
const linked = inline(el("p"), "the [Sony WH-CH520](https://www.amazon.in/dp/B0X) at ₹2,999");
const a = linked.all(tag("a"))[0];
assert.equal(a.href, "https://www.amazon.in/dp/B0X");
assert.equal(a.textContent, "ASony WH-CH520");                        // the mark's letter, then the name
assert.equal(a.all((n) => n.className === "site-mark")[0].textContent, "A");
assert.equal(inline(el("p"), "[x](javascript:alert(1))").all(tag("a")).length, 0);
// A picture of an output file, ![Chart](/path), is the file's link with no stray "!" (the picture itself is the
// produced file's card); a link or address in angle brackets loses its brackets.
const pictured = inline(el("p"), "![Chart](/app/uploads/outputs/monthly-revenue.png)");
assert.equal(pictured.textContent, "Chart");
assert.equal(pictured.all(tag("a"))[0].dataset.path, "/app/uploads/outputs/monthly-revenue.png");
const bracketed = inline(el("p"), "<[monthly-revenue.png](/app/uploads/outputs/monthly-revenue.png)>");
assert.equal(bracketed.textContent, "monthly-revenue.png");
assert.equal(bracketed.all(tag("a")).length, 1);
const auto = inline(el("p"), "See <https://www.nps.gov/zion/index.htm> for hours.");
assert.equal(auto.all(tag("a"))[0].href, "https://www.nps.gov/zion/index.htm");
assert.ok(!auto.textContent.includes("<") && !auto.textContent.includes(">"));
const webPicture = inline(el("p"), "![Zion](https://www.nps.gov/zion.jpg)");
assert.equal(webPicture.all(tag("a"))[0].href, "https://www.nps.gov/zion.jpg");
assert.ok(!webPicture.textContent.startsWith("!"));
assert.equal(inline(el("p"), "![x](javascript:alert(1))").all(tag("a")).length, 0);
assert.equal(inline(el("p"), "<[x](javascript:alert(1))>").all(tag("a")).length, 0);
assert.equal(inline(el("p"), "3 < 4 and 5 > 2").textContent, "3 < 4 and 5 > 2");
// What only looks like a picture or a bracketed link is shown exactly as written, "!" and brackets included.
for (const text of ["![ready] is false", "![draft](plot.png)", "<[bad](rel.png)>"]) {
  const plain = inline(el("p"), text);
  assert.equal(plain.textContent, text);
  assert.equal(plain.all(tag("a")).length, 0);
}
const mixedPlain = inline(el("p"), "![ready] is `false`, **![draft](plot.png)** and ![Chart](/app/uploads/outputs/c.png)");
assert.equal(mixedPlain.textContent, "![ready] is false, ![draft](plot.png) and Chart");
assert.equal(mixedPlain.all(tag("code"))[0].textContent, "false");
assert.equal(mixedPlain.all(tag("strong"))[0].textContent, "![draft](plot.png)");
const chartLink = mixedPlain.all(tag("a"))[0];
assert.equal(chartLink.className, "link named file-link");
assert.equal(chartLink.href, "#");
chartLink.listeners.click({preventDefault() {}});
assert.deepEqual(opened, [["open-file", {path: "/app/uploads/outputs/c.png"}]]);
// An address in angle brackets is the whole of what they hold; a link's address may hold balanced brackets.
const links = (text) => inline(el("p"), text).all(tag("a")).map((n) => n.href);
assert.deepEqual(links("<https://en.wikipedia.org/wiki/Foo_(bar)>"), ["https://en.wikipedia.org/wiki/Foo_(bar)"]);
assert.equal(inline(el("p"), "<https://en.wikipedia.org/wiki/Foo_(bar)>").textContent, "Een.wikipedia.org/wiki/Foo_(bar)");
assert.deepEqual(links("<https://example.com/wow!>"), ["https://example.com/wow!"]);
assert.deepEqual(links("[Foo](https://en.wikipedia.org/wiki/Foo_(bar))"), ["https://en.wikipedia.org/wiki/Foo_(bar)"]);
assert.equal(inline(el("p"), "<[Foo](https://en.wikipedia.org/wiki/Foo_(bar))>").textContent, "EFoo");
assert.equal(inline(el("p"), "(see [a](https://x.example/y))").textContent, "(see Xa)");
// A full stop after an address is prose, not part of it.
const bare = inline(el("p"), "See https://example.com/a.");
assert.deepEqual([bare.all(tag("a"))[0].href, bare.textContent], ["https://example.com/a", "See Eexample.com/a."]);
assert.deepEqual(links("<https://example.com/a>."), ["https://example.com/a"]);
// A link in bold is a link, in bold.
const bold = inline(el("p"), "Headline: **[ICC vows to protect court](https://www3.nhk.or.jp/nhkworld/news/1/)** today");
assert.equal(bold.all(tag("strong")).length, 1);
assert.equal(bold.all(tag("strong"))[0].all(tag("a"))[0].href, "https://www3.nhk.or.jp/nhkworld/news/1/");
assert.ok(!bold.textContent.includes("]("));

// Text from a page stays text: tags are shown as written, never made into elements.
const hostile = messages('<img src=x onerror=alert(1)> <script>bad()</script> **<b>bold</b>**');
assert.equal(hostile[0].all(tag("img")).length + hostile[0].all(tag("script")).length + hostile[0].all(tag("b")).length, 0);
assert.ok(hostile[0].textContent.includes("<script>bad()</script>"));

// Item cards come from the structure given, each field as text; only an http(s) address makes a card a link.
const row = itemCards([{name: "Pixel 10a <b>", price: "₹50,999", seller: "Amazon", url: "https://www.amazon.in/dp/B0X", image: "abc-i0.jpg"},
                       {name: "Other", url: "javascript:alert(1)"}], (name) => "/api/shots/" + name);
const [first, second] = row.childNodes;
assert.equal(first.tagName, "A");
assert.equal(first.href, "https://www.amazon.in/dp/B0X");
assert.equal(first.all(tag("img"))[0].src, "/api/shots/abc-i0.jpg");
assert.equal(first.all((n) => n.className === "item-name")[0].textContent, "Pixel 10a <b>");
assert.equal(first.all((n) => n.className === "item-price")[0].textContent, "₹50,999");
assert.equal(second.tagName, "DIV");
assert.equal(second.all((n) => n.className === "item-letter")[0].textContent, "O");
assert.equal(markdown(el("div"), "one\n\ntwo").all(tag("p")).length, 2);

// A list whose every line opens with a bold name is marked to be shown in normal weight; other lists are not.
assert.ok(messages("- **A** one\n- **B** two")[0].all(tag("ul"))[0].className.includes("md-calm"));
assert.ok(!messages("- **A** one\n- plain two")[0].all(tag("ul"))[0].className.includes("md-calm"));

// With cards shown, a list that goes through the same items again is not said twice: what each line adds goes
// on its card, and the cards follow the words (or lead them when the words say "above").
const shown = [{name: "boAt Rockerz 430 Gen 2 (60H battery, ENC)", price: "₹1,499", url: "https://shop.example/a"},
               {name: "GOBOULT Mustang Q (70H battery)", price: "₹2,499", url: "https://shop.example/b"}];
const reply = "Two good ones under ₹3,000:\n\n- **boAt Rockerz 430 Gen 2** at ₹1,499: rated 4.1 from 44,000 ratings.\n" +
              "- **GOBOULT Mustang Q** at ₹2,499: rated 4.2, with noise cancelling.\n\nThe boAt is the better buy.";
const parts = answer(reply, shown, (n) => n);
assert.deepEqual(parts.map((p) => p.className.split(" ")[0]), ["say", "say", "items"]);
assert.equal(parts.flatMap((p) => p.all(tag("ul"))).length, 0);
const notes = parts[2].all((n) => n.className === "item-note").map((n) => n.textContent);
assert.deepEqual(notes, ["Rated 4.1 from 44,000 ratings.", "Rated 4.2, with noise cancelling."]);
assert.equal(parts[0].textContent, "Two good ones under ₹3,000.");        // no colon left pointing at nothing
assert.equal(shown[0].note, undefined);                                  // what was given is not changed
assert.equal(answer("The three are shown above.", shown, (n) => n)[0].className.split(" ")[0], "items");
// A list about other things stays, and an answer without cards is as before.
const other = answer("Shown below.\n\n- **Delivery** is free\n- **Returns** within 10 days", shown, (n) => n);
assert.equal(other.flatMap((p) => p.all ? p.all(tag("ul")) : []).length, 1);
assert.equal(answer("one\n\ntwo", [], (n) => n).length, 2);

// Numbered comparison tables promote column 1 as title, and multilingual price columns (Preço, Precio, etc.)
// elevate to the card's top-right price slot.
const pt = messages("| # | Empresa | Saída | Chegada | Preço |\n|---|---|---|---|---|\n| 3 | Buser (semi-leito) | 11:30 | 19:20 | R$ 124,90 |");
const ptCard = pt[0].all((n) => n.className === "md-card")[0];
assert.equal(ptCard.all((n) => n.className === "md-card-title")[0].textContent, "Buser (semi-leito)");
assert.equal(ptCard.all((n) => n.className === "md-card-price")[0].textContent, "R$ 124,90");
assert.equal(ptCard.all((n) => n.className === "md-card-line").length, 2);

// Numeric data columns with non-index headers (Year, ID, etc.) stay visible as the card title instead of being dropped.
const fin = messages("| Year | Revenue | Costs | Profit |\n|---|---|---|---|\n| 2024 | $10M | $6M | $4M |\n| 2025 | $14M | $8M | $6M |");
const finCard = fin[0].all((n) => n.className === "md-card")[0];
assert.equal(finCard.all((n) => n.className === "md-card-title")[0].textContent, "2024");
// The machine is "this Mac" on a Mac and "this computer" on a Linux PC, whatever the app guessed first.
setHost("linux");
assert.deepEqual([onMac(), thisMachine(), thisMachine(true), yourMachine(), hostBrowser(), hostBrowser(true)],
                 [false, "this computer", "This computer", "your computer", "local browser", "Local browser"]);
setHost("mac");
assert.deepEqual([onMac(), thisMachine(), thisMachine(true), yourMachine(), hostBrowser(), hostBrowser(true)],
                 [true, "this Mac", "This Mac", "your Mac", "Mac browser", "Mac browser"]);
setHost("");                                                              // nothing said: the last word stands
assert.equal(thisMachine(), "this Mac");
const {cookingTime} = await import(new URL("./rich.js", new URL("file://" + process.argv[2])));
assert.equal(cookingTime("Soak rice in water. (20 minutes)"), 1200);
assert.equal(cookingTime("Bake for 1 hour."), 3600);
assert.equal(cookingTime("Whisk for 30 seconds."), 30);
for (const text of ["Cook 3–4 minutes.", "Cook 3 to 4 minutes", "Rest 1.5 hours.", "Bake for 1 hour 30 minutes.",
                    "Cool in about 10 minutes", "Simmer for 5 minutes or until tender", "Total cook time 25 minutes",
                    "Cook for 0 minutes", "Bake for 36 hours", "Train delay of 20 minutes"])
  assert.equal(cookingTime(text), 0, text);
console.log("ok");
