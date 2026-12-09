import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui

// Poros on the bar: its mark and, while a run trains, the run's step, loss and time left over a
// line that fills. A click opens the panel (PorosPanel.qml): the run, a new one, the last ones.
// This file holds every command the plugin runs; `poros omarchy bar` is the run on the bar and
// `poros agents` the rest, each one JSON object on stdout.
Panel {
  id: root
  ipcTarget: "poros"

  // the poros on the shell's PATH; `poros omarchy install` writes in the path of its own
  readonly property string poros: "poros"
  property var now: ({ text: "", recent: [] })  // poros omarchy bar
  property var machine: ({})  // poros agents machine
  property var models: []  // poros agents model list: those certified here, then on disk, first
  property var files: []  // the newest .jsonl files in the home folder
  property var check: null  // poros agents train ... --check, for the form below
  property var agreed: []  // the confirmations said yes to so far (their ids), one click each
  property var fits: ({})  // model -> what its last check said, for the list
  property string model: ""
  property string dataPath: ""
  property string steps: ""
  property string started: ""  // what the last start said when it did not start
  readonly property var run: now.run || null
  readonly property bool startingNow: starting.running
  readonly property bool stoppingNow: stopping.running
  readonly property string home: Quickshell.env("HOME")
  readonly property bool live: !!run && ["succeeded", "failed", "cancelled"].indexOf(run.state) < 0

  // Every colour is the Omarchy theme's, live: text is its foreground, quieter text and lines
  // are the foreground mixed into its background, controls take the shell's own state fills
  // and borders. The accent marks what is live and the one action that starts; `brand` is the
  // mark's colour.
  readonly property var theme: Commons.Color
  readonly property color ink: theme.foreground
  readonly property color ground: theme.background
  readonly property color accent: theme.accent
  readonly property color urgent: theme.urgent
  readonly property color brand: accent
  readonly property color dim: legible(0.6)  // secondary text: 4.5:1 on the ground where the theme allows it
  readonly property color faint: tone(0.4)  // what cannot be used yet
  readonly property color line: Qt.rgba(ink.r, ink.g, ink.b, 0.12)
  readonly property int radius: Math.round(Style.cornerRadius / 2)
  function fill(focused, hot) { return Style.controlFill(focused, hot, ink, accent) }
  function edge(focused, hot) { return Style.controlBorder(focused, hot, ink, accent) }
  function tone(p) { return Qt.tint(ground, Qt.rgba(ink.r, ink.g, ink.b, p)) }
  function luma(c) {
    var f = function(x) { return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4) }
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b)
  }
  function contrast(a, b) { var x = luma(a), y = luma(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05) }
  function legible(p) { while (p < 1 && contrast(tone(p), ground) < 4.5) p += 0.05; return tone(Math.min(p, 1)) }
  // text on a fill: the theme's own pair where it reads, else black or white
  function on(fill) {
    var all = [ground, ink, Qt.rgba(0, 0, 0, 1), Qt.rgba(1, 1, 1, 1)]
    return all.filter(function(c) { return contrast(c, fill) >= 4.5 })[0]
        || all.sort(function(a, b) { return contrast(b, fill) - contrast(a, fill) })[0]
  }

  FontLoader { id: monoFont; source: "fonts/GeistMono-Regular.ttf" }
  FontLoader { id: pixelFont; source: "fonts/GeistPixel-Square.ttf" }
  readonly property string mono: monoFont.status === FontLoader.Ready ? monoFont.name : Style.font.family
  readonly property string pixel: pixelFont.status === FontLoader.Ready ? pixelFont.name : mono

  function parsed(text, fallback) {
    try { return JSON.parse(text) } catch (e) { return fallback }
  }
  function refresh() { if (!poll.running) poll.running = true }

  // ---- the form: a check whenever it changes, and the start the check offers
  function trainArgs() {
    var args = [poros, "agents", "train", model, "--data", dataPath]
    return steps !== "" ? args.concat(["--steps", steps]) : args
  }
  function recheck() {
    check = null
    started = ""
    agreed = []
    if (opened && model !== "" && dataPath !== "") checkSoon.restart()
  }
  onModelChanged: recheck()
  onDataPathChanged: { fits = ({}); recheck() }
  onStepsChanged: recheck()

  // Whether a check says a model fits; with the list open, each model is checked in turn, one
  // process at a time, so every row comes to say it
  function fitOf(c) {
    if (!c || c.error) return "–"
    return c.fits === false || (c.questions || []).some(function(q) { return q.id === "wont_fit" })
      ? "won't fit" : "fits"
  }
  function noteFit(id, c) { var f = Object.assign({}, fits); f[id] = fitOf(c); fits = f }
  property bool sweep: false
  onSweepChanged: sweepNext()
  function sweepNext() {
    var next = models.filter(function(m) { return !(m.id in fits) })[0]
    if (!sweep || !next || sweeping.running || dataPath === "") return
    sweeping.model = next.id
    sweeping.command = [poros, "agents", "train", next.id, "--data", dataPath, "--check"]
    sweeping.running = true
  }

  // What the check says, and what Start does: each confirmation in turn, its own prompt and its
  // own click (never the combined "all"), the last one starting the run; none when it cannot fit
  readonly property var confirms: ["--download", "--yes", "-y", "--force", "--allow-unvalidated",
                                   "--unvalidated"]
  readonly property var verdict: {
    if (!check) return { busy: checking.running, text: checking.running ? "Checking" : "", command: "" }
    if (check.error) return { text: check.error.message, command: "", refused: true }
    var asks = (check.questions || []).filter(function(q) { return q.id !== "all" })
    var big = asks.filter(function(q) { return q.id === "wont_fit" })[0]
    if (big || check.fits === false)
      return { text: "Won't fit here", detail: big ? big.prompt.split(/[.:]/)[0] : check.fit_basis, command: "", refused: true }
    var own = asks.filter(function(q) {
      return q.choices.length === 1 && confirms.indexOf(q.choices[0].value) >= 0
    })
    var other = asks.filter(function(q) {  // a yes this panel does not give: the terminal's
      return q.choices.length === 1 && /^-/.test(q.choices[0].value) && own.indexOf(q) < 0
    })[0] || (own.length ? null : asks[0])
    if (other)
      return { text: other.prompt, detail: "Answer it in a terminal: poros train", command: "", refused: true }
    var left = own.filter(function(q) { return agreed.indexOf(q.id) < 0 })
    var ask = left[0]
    var plan = check.plan || {}
    return {
      text: ask ? ask.prompt : (check.fits ? "Fits this GPU" : "Should fit, not measured here"),
      detail: (own.length > 1 && ask ? (own.length - left.length + 1) + " of " + own.length + " · " : "")
              + plan.steps + " steps · " + plan.seq_len + " tokens · " + plan.rows + " rows",
      steps: plan.steps,
      button: ask ? ask.choices[0].label : "Start",
      command: "start",
      id: ask ? ask.id : "",
      last: left.length <= 1,
      flags: own.map(function(q) { return q.choices[0].value })
                .filter(function(f, i, all) { return all.indexOf(f) === i })
    }
  }

  // Start runs this form's own train command, never a command string, with only the flags of the
  // confirmations clicked through, each its own argument
  function start() {
    if (verdict.command === "" || starting.running) return
    if (!verdict.last) { agreed = agreed.concat([verdict.id]); return }
    starting.command = trainArgs().concat(verdict.flags)
    starting.running = true
  }
  function stop(id) {
    stopping.command = [poros, "agents", "run", "stop", id]
    stopping.running = true
  }
  // In a terminal: a live run followed to its end, an ended one's card, until a key
  function openRun(id) {
    Quickshell.execDetached(["omarchy-launch-tui", "--app-id=org.omarchy.poros", "bash", "-c",
                             "\"$0\" runs \"$1\"; read -rsn1", poros, id])
    close()
  }

  onOpenedChanged: if (opened) {
    refresh()
    if (!probe.running) probe.running = true
    if (!listing.running && models.length === 0) listing.running = true
    if (!finding.running) finding.running = true
    recheck()
  }

  Process {
    id: poll
    command: [root.poros, "omarchy", "bar"]
    stdout: StdioCollector { waitForEnd: true; onStreamFinished: root.now = root.parsed(text, root.now) }
  }
  Timer {
    interval: root.live || root.opened ? 3000 : 10000
    running: true
    repeat: true
    triggeredOnStart: true
    onTriggered: root.refresh()
  }
  Process {
    id: probe
    command: [root.poros, "agents", "machine"]
    stdout: StdioCollector { waitForEnd: true; onStreamFinished: root.machine = root.parsed(text, root.machine) }
  }
  Process {
    id: listing
    command: [root.poros, "agents", "model", "list"]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        var all = (root.parsed(text, {}).models || [])
        var rank = function(m) { return (m.certified_here || []).length ? 0 : (m.cached ? 1 : 2) }
        root.models = all.map(function(m, i) { return [rank(m), i, m] })
          .sort(function(a, b) { return a[0] - b[0] || a[1] - b[1] }).map(function(x) { return x[2] })
        if (root.model === "" && root.models.length) root.model = root.models[0].id
      }
    }
  }
  Process {
    id: finding
    command: ["sh", "-c", "find ~ -maxdepth 3 -name '.*' -prune -o -name '*.jsonl' -type f "
                          + "-printf '%T@ %p\\n' 2>/dev/null | sort -rn | head -4 | cut -d' ' -f2-"]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        root.files = text.split("\n").filter(function(f) { return f !== "" })
        if (root.dataPath === "" && root.files.length) root.dataPath = root.files[0]
      }
    }
  }
  Timer {
    id: checkSoon
    interval: 400
    onTriggered: {
      if (checking.running) return restart()
      checking.model = root.model
      checking.key = root.trainArgs().join("\n")
      checking.command = root.trainArgs().concat(["--check"])
      checking.running = true
    }
  }
  Process {
    id: checking
    property string model
    property string key  // the settings it checked: a result for older ones is dropped
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        var c = root.parsed(text, { error: { message: "Could not check this run" } })
        root.noteFit(checking.model, c)
        if (checking.key === root.trainArgs().join("\n") && !checkSoon.running) root.check = c
      }
    }
  }
  Process {
    id: sweeping
    property string model
    stdout: StdioCollector { waitForEnd: true; onStreamFinished: root.noteFit(sweeping.model, root.parsed(text, null)) }
    onExited: Qt.callLater(root.sweepNext)
  }
  Process {
    id: starting
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        var said = root.parsed(text, { error: { message: "Could not start this run" } })
        root.recheck()
        root.started = said.error ? said.error.message : ""
        root.refresh()
      }
    }
  }
  Process {
    id: stopping
    onExited: root.refresh()
  }

  // ---- the bar
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    labelVisible: false
    hasVisualContent: true
    fixedWidth: label.visible ? content.width + Style.space(18) : Style.bar.iconSlot
    tooltipText: root.now.tooltip || ""
    onPressed: root.toggle()

    Row {
      id: content
      x: Math.round((parent.width - width) / 2)
      y: Math.round((parent.height - height) / 2)
      spacing: Style.space(8)

      Mark { y: Math.round((parent.height - height) / 2); color: root.brand }  // whole pixels: crisp
      Text {
        id: label
        anchors.verticalCenter: parent.verticalCenter
        visible: text !== "" && !button.vertical  // a bar on a side edge shows the mark alone
        text: root.run ? root.run.label : ""
        textFormat: Text.PlainText
        color: button.foreground
        font.family: root.mono
        font.pixelSize: Style.font.body
      }
    }

    // the run's progress, under what the bar says of it
    Rectangle {
      visible: root.live && root.run.total > 0
      x: content.x
      y: Math.round(content.y + content.height + Style.space(3))
      width: content.width
      height: 1
      color: Qt.rgba(button.foreground.r, button.foreground.g, button.foreground.b, 0.18)
      Rectangle {
        width: root.run && root.run.total ? Math.round(parent.width * root.run.step / root.run.total) : 0
        height: 1
        color: root.accent
      }
    }
  }

  KeyboardPanel {
    id: panel
    anchorItem: button
    owner: root
    bar: root.bar
    open: root.opened
    focusTarget: keys
    padding: Style.space(20)
    contentWidth: panel.fittedContentWidth(Style.space(400))
    contentHeight: panel.fittedContentHeight(sheet.implicitHeight, Style.space(720))

    PanelKeyCatcher {
      id: keys
      anchors.fill: parent
      blocked: sheet.typing
      onCloseRequested: root.close()
      onTabRequested: function(direction) { root.switchPanel(direction) }

      Flickable {
        anchors.fill: parent
        contentHeight: sheet.implicitHeight
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        interactive: contentHeight > height

        PorosPanel { id: sheet; host: root; width: parent.width }
      }
    }
  }
}
