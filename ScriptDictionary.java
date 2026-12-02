package com.example.captionbridge;

import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.util.Log;

import java.io.File;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

/**
 * Local game-script dictionary backed by a downloaded SQLite file.
 *
 * Matching order:
 * 1) Exact normalized text.
 * 2) Exact text after removing all spaces (handles OCR word joining/splitting).
 * 3) Safe substring matching.
 * 4) Fuzzy character and ordered-word matching.
 *
 * A match advances the script cursor only after it passes the confidence rules.
 * The database is always opened read-only.
 */
public final class ScriptDictionary {
    private static final String TAG = "ScriptDictionary";

    private static final int WINDOW_LINES = 60;
    private static final int LOOKBACK_LINES = 3;

    // Character-level fuzzy thresholds. Short phrases require higher confidence.
    private static final int MIN_FUZZY_COMPACT_LENGTH = 6;
    private static final int MIN_TOKEN_COUNT = 3;
    private static final double MIN_CHAR_SCORE_LONG = 0.84d;
    private static final double MIN_CHAR_SCORE_MEDIUM = 0.90d;
    private static final double MIN_CHAR_SCORE_SHORT = 0.94d;
    private static final double MIN_TOKEN_SCORE = 0.78d;

    // Substring matches are useful when OCR captures only part of a subtitle,
    // but the shorter side must cover enough of the longer side.
    private static final int MIN_SUBSTRING_LENGTH = 10;
    private static final double MIN_SUBSTRING_COVERAGE = 0.68d;

    private static final double MIN_JOINED_SCORE = 0.80d;

    private static final Pattern SENTENCE_SPLIT =
            Pattern.compile("(?<=[.!?\\u061F\\u2026])\\s+");

    public static final class Match {
        public final String arabic;
        public final String speaker;
        public final long rowId;
        public final int sentenceIndex;
        public final String method;
        /** Character edit distance for diagnostics; not a percentage. */
        public final int distance;
        /** Confidence from 0.0 to 1.0. */
        public final double similarity;

        Match(String arabic, long rowId, int sentenceIndex,
              String method, int distance, double similarity) {
            this.arabic = arabic;
            this.speaker = extractSpeaker(arabic);
            this.rowId = rowId;
            this.sentenceIndex = sentenceIndex;
            this.method = method;
            this.distance = distance;
            this.similarity = similarity;
        }
    }

    private static final class Line {
        final long rowId;
        final int sentenceIndex;
        final String normalized;
        final String compact;
        final String[] tokens;
        final String english;
        final String arabic;

        Line(long rowId, int sentenceIndex, String normalized,
             String english, String arabic) {
            this.rowId = rowId;
            this.sentenceIndex = sentenceIndex;
            this.normalized = normalized;
            this.compact = compact(normalized);
            this.tokens = splitTokens(normalized);
            this.english = english;
            this.arabic = arabic;
        }
    }

    private static final class Candidate {
        final int index;
        final Match match;
        final boolean joinedPair;

        Candidate(int index, Match match, boolean joinedPair) {
            this.index = index;
            this.match = match;
            this.joinedPair = joinedPair;
        }
    }

    private static volatile ScriptDictionary instance;

    private final List<Line> lines = new ArrayList<>();
    private boolean loaded = false;
    private int cursor = 0;
    private String loadedPath = "";

    private ScriptDictionary() {
    }

    /** Open a downloaded script. The database is never modified. */
    public static synchronized ScriptDictionary open(File dbFile) {
        if (instance == null) {
            instance = new ScriptDictionary();
        }

        String path = dbFile == null ? "" : dbFile.getAbsolutePath();

        if (path.isEmpty()) {
            instance.lines.clear();
            instance.loaded = false;
            instance.loadedPath = "";
            instance.cursor = 0;
            return instance;
        }

        if (!path.equals(instance.loadedPath) || !instance.loaded) {
            instance.load(dbFile);
            instance.loadedPath = path;
        }

        instance.reset();
        return instance;
    }

    public static ScriptDictionary get() {
        return instance;
    }

    public synchronized void reset() {
        cursor = 0;
    }

    public synchronized boolean isLoaded() {
        return loaded;
    }

    /**
     * Find the best script line in the forward window, then in a small lookback.
     * The cursor is changed only for a confident forward match.
     */
    public synchronized Match lookup(String text) {
        if (!loaded || lines.isEmpty()) return null;

        String query = normalize(text);
        String queryCompact = compact(query);
        if (queryCompact.length() < 4) return null;

        int start = Math.max(0, Math.min(cursor, lines.size()));
        int end = Math.min(lines.size(), start + WINDOW_LINES);

        Candidate forward = findBest(query, queryCompact, start, end, true);
        Candidate joinedForward = findBestJoined(
                query, queryCompact, start, end, true
        );

        Candidate selected = chooseBetween(forward, joinedForward);
        if (selected != null) return resolve(selected, true);

        int backStart = Math.max(0, start - LOOKBACK_LINES);
        int backEnd = start;
        if (backEnd > backStart) {
            Candidate back = findBest(query, queryCompact,
                    backStart, backEnd, false);
            Candidate joinedBack = findBestJoined(
                    query, queryCompact, backStart, backEnd, false
            );
            Candidate backSelected = chooseBetween(back, joinedBack);
            if (backSelected != null) return resolve(backSelected, false);
        }

        return null;
    }

    private Candidate chooseBetween(Candidate regular, Candidate joined) {
        if (regular == null) return joined;
        if (joined == null) return regular;

        // Do not replace an exact or near-exact single-line match with two lines.
        if (regular.match.similarity >= 0.995d
                && (regular.match.method.contains("exact")
                || regular.match.method.contains("compact-exact"))) {
            return regular;
        }

        if (regular.match.method.contains("substring")) return joined;

        return joined.match.similarity >= MIN_JOINED_SCORE
                && joined.match.similarity > regular.match.similarity + 0.04d
                ? joined : regular;
    }

    private Match resolve(Candidate candidate, boolean advance) {
        if (candidate.joinedPair) {
            if (advance) cursor = candidate.index + 2;
            Match match = candidate.match;
            Log.d(TAG, "JOINED PAIR row=" + match.rowId + "."
                    + match.sentenceIndex + " score="
                    + String.format(Locale.ROOT, "%.3f", match.similarity));
            return match;
        }
        return finish(candidate.index, candidate.match, advance);
    }

    private Candidate findBest(String query, String queryCompact,
                           int start, int end, boolean advance) {
        Candidate best = null;

        for (int i = start; i < end; i++) {
            Line line = lines.get(i);
            Match candidate = compare(query, queryCompact,
                    line.normalized, line.compact, line.tokens,
                    line.arabic, line.rowId, line.sentenceIndex, advance);

            if (candidate == null) continue;

            if (best == null
                    || candidate.similarity > best.match.similarity + 0.0001d) {
                best = new Candidate(i, candidate, false);
            }
        }

        return best;
    }

    private Candidate findBestJoined(String query, String queryCompact,
                                     int start, int end, boolean advance) {
        Candidate best = null;

        for (int i = start; i + 1 < end; i++) {
            Line first = lines.get(i);
            Line second = lines.get(i + 1);
            if (!consecutive(first, second)) continue;

            String combinedNormalized =
                    first.normalized + " " + second.normalized;
            String combinedCompact = compact(combinedNormalized);
            String[] combinedTokens = splitTokens(combinedNormalized);
            String arabic = first.arabic.trim() + " " + second.arabic.trim();

            Match candidate = compare(query, queryCompact,
                    combinedNormalized, combinedCompact, combinedTokens,
                    arabic, first.rowId, first.sentenceIndex, advance);

            if (candidate == null || candidate.similarity < MIN_JOINED_SCORE) {
                continue;
            }

            if (best == null
                    || candidate.similarity > best.match.similarity + 0.0001d) {
                best = new Candidate(i, candidate, true);
            }
        }

        return best;
    }

    private Match compare(String query, String queryCompact,
                          String candidate, String candidateCompact,
                          String[] candidateTokens, String arabic,
                          long rowId, int sentenceIndex, boolean advance) {
        if (query.equals(candidate)) {
            return new Match(arabic, rowId, sentenceIndex,
                    method("exact", advance), 0, 1.0d);
        }

        if (queryCompact.equals(candidateCompact)) {
            return new Match(arabic, rowId, sentenceIndex,
                    method("compact-exact", advance), 0, 1.0d);
        }

        int minLength = Math.min(queryCompact.length(),
                candidateCompact.length());

        if (minLength >= MIN_SUBSTRING_LENGTH
                && (candidateCompact.contains(queryCompact)
                || queryCompact.contains(candidateCompact))) {
            double coverage = (double) minLength
                    / Math.max(queryCompact.length(), candidateCompact.length());

            if (coverage >= MIN_SUBSTRING_COVERAGE) {
                return new Match(arabic, rowId, sentenceIndex,
                        method("substring", advance), 0, coverage);
            }
        }

        if (minLength < MIN_FUZZY_COMPACT_LENGTH) return null;

        int charDistance = levenshtein(queryCompact, candidateCompact);
        int maxCharLength = Math.max(queryCompact.length(),
                candidateCompact.length());
        double charScore = maxCharLength == 0 ? 0d
                : 1d - (double) charDistance / maxCharLength;

        double requiredCharScore;
        if (minLength >= 12) {
            requiredCharScore = MIN_CHAR_SCORE_LONG;
        } else if (minLength >= 8) {
            requiredCharScore = MIN_CHAR_SCORE_MEDIUM;
        } else {
            requiredCharScore = MIN_CHAR_SCORE_SHORT;
        }

        String[] queryTokens = splitTokens(query);
        double tokenScore = 0d;
        if (queryTokens.length >= MIN_TOKEN_COUNT
                && candidateTokens.length >= MIN_TOKEN_COUNT) {
            tokenScore = orderedTokenSimilarity(queryTokens, candidateTokens);
        }

        double score = Math.max(charScore, tokenScore);
        boolean charAccepted = charScore >= requiredCharScore;
        boolean tokenAccepted = tokenScore >= MIN_TOKEN_SCORE;

        if (!charAccepted && !tokenAccepted) return null;

        String matchMethod = tokenAccepted && tokenScore > charScore
                ? "ocr-words" : "fuzzy-compact";

        return new Match(arabic, rowId, sentenceIndex,
                method(matchMethod, advance), charDistance, score);
    }

    /**
     * Ordered token edit similarity. Unlike unordered word matching, this
     * penalizes reordered words and repeated-word mismatches.
     */
    private static double orderedTokenSimilarity(String[] a, String[] b) {
        if (a.length == 0 || b.length == 0) return 0d;

        double[] previous = new double[b.length + 1];
        double[] current = new double[b.length + 1];

        for (int j = 0; j <= b.length; j++) previous[j] = j;

        for (int i = 1; i <= a.length; i++) {
            current[0] = i;

            for (int j = 1; j <= b.length; j++) {
                double substitution = previous[j - 1]
                        + tokenSubstitutionCost(a[i - 1], b[j - 1]);

                current[j] = Math.min(
                        Math.min(current[j - 1] + 1d, previous[j] + 1d),
                        substitution
                );
            }

            double[] swap = previous;
            previous = current;
            current = swap;
        }

        double denominator = Math.max(a.length, b.length);
        return denominator == 0d ? 0d
                : Math.max(0d, 1d - previous[b.length] / denominator);
    }

    private static double tokenSubstitutionCost(String a, String b) {
        if (a.equals(b)) return 0d;

        int maxLength = Math.max(a.length(), b.length());
        if (maxLength == 0) return 0d;

        int distance = levenshtein(a, b);
        double ratio = (double) distance / maxLength;

        // A small OCR spelling error is cheaper than replacing a whole word.
        if (distance <= wordTolerance(a, b) && ratio <= 0.40d) {
            return ratio;
        }
        return 1d;
    }

    private static int wordTolerance(String a, String b) {
        int len = Math.min(a.length(), b.length());
        if (len <= 4) return 1;
        return Math.min(2, Math.max(1, len / 4));
    }

    private static String method(String name, boolean advance) {
        return advance ? name : "back-" + name;
    }

    /** Two lines are adjacent when they follow in the same row or start the next row. */
    private static boolean consecutive(Line first, Line second) {
        if (first.rowId == second.rowId) {
            return second.sentenceIndex == first.sentenceIndex + 1;
        }
        return second.sentenceIndex == 0;
    }

    private Match finish(int index, Match match, boolean advance) {
        Line line = lines.get(index);
        Line next = index + 1 < lines.size() ? lines.get(index + 1) : null;
        boolean joined = false;
        Match result = match;

        /*
         * Some subtitles continue on the next script line without terminal
         * punctuation. Preserve the existing continuation behavior.
         */
        if (next != null && continues(line, next)
                && match.similarity >= 0.90d
                && !match.method.contains("substring")) {
            String combined = line.arabic.trim() + " " + next.arabic.trim();
            Log.d(TAG, "JOINED NEXT row=" + line.rowId + "."
                    + line.sentenceIndex + " -> " + next.rowId + "."
                    + next.sentenceIndex + " en=" + preview(line.english));

            result = new Match(combined, match.rowId, match.sentenceIndex,
                    match.method + "+joined", match.distance,
                    match.similarity);
            joined = true;
        }

        if (advance) cursor = index + (joined ? 2 : 1);
        return result;
    }

    /** True when the next line continues the matched sentence mid-phrase. */
    private static boolean continues(Line line, Line next) {
        String english = line.english.trim();
        String following = next.english.trim();

        if (english.isEmpty() || following.isEmpty()) return false;
        if (line.arabic.trim().isEmpty() || next.arabic.trim().isEmpty()) {
            return false;
        }

        char last = english.charAt(english.length() - 1);
        if (last == '.' || last == '!' || last == '?'
                || last == '\u061F' || last == '\u2026') {
            return false;
        }

        if (next.rowId == line.rowId) {
            if (next.sentenceIndex != line.sentenceIndex + 1) return false;
        } else if (next.sentenceIndex != 0) {
            return false;
        }

        return Character.isLowerCase(following.charAt(0));
    }

    private static String preview(String text) {
        return text.length() > 60 ? text.substring(0, 60) : text;
    }

    /**
     * Load the dictionary. If sentence counts differ between English and
     * Arabic, keep the whole database row together instead of silently
     * truncating one side and pairing potentially unrelated sentences.
     */
    private void load(File dbFile) {
        lines.clear();
        loaded = false;
        cursor = 0;

        if (dbFile == null || !dbFile.isFile()) {
            Log.w(TAG, "Script dictionary file is missing");
            return;
        }

        SQLiteDatabase db = null;
        Cursor c = null;

        try {
            db = SQLiteDatabase.openDatabase(
                    dbFile.getAbsolutePath(), null,
                    SQLiteDatabase.OPEN_READONLY
            );

            c = db.rawQuery(
                    "SELECT id, english, arabic FROM dialogues ORDER BY id",
                    null
            );

            int mismatches = 0;
            int skipped = 0;

            while (c.moveToNext()) {
                long id = c.getLong(0);
                String english = c.getString(1);
                String arabic = c.getString(2);

                if (english == null || arabic == null
                        || english.trim().isEmpty()
                        || arabic.trim().isEmpty()) {
                    skipped++;
                    continue;
                }

                String[] enParts = splitSentences(english);
                String[] arParts = splitSentences(arabic);

                if (enParts.length == 0 || arParts.length == 0) {
                    skipped++;
                    continue;
                }

                if (enParts.length != arParts.length) {
                    mismatches++;
                    addLine(id, 0, english, arabic);
                    continue;
                }

                for (int i = 0; i < enParts.length; i++) {
                    addLine(id, i, enParts[i], arParts[i]);
                }
            }

            loaded = !lines.isEmpty();

            Log.i(TAG, "Script dictionary loaded: file=" + dbFile.getName()
                    + " rows=" + c.getCount()
                    + " lines=" + lines.size()
                    + " mismatches=" + mismatches
                    + " skipped=" + skipped
                    + " loaded=" + loaded);

        } catch (Exception e) {
            Log.e(TAG, "Script dictionary load failed: "
                    + e.getClass().getSimpleName(), e);
            lines.clear();
            loaded = false;
        } finally {
            if (c != null) c.close();
            if (db != null) db.close();
        }
    }

    private void addLine(long rowId, int sentenceIndex,
                         String english, String arabic) {
        String normalized = normalize(english);
        if (normalized.isEmpty()) return;

        lines.add(new Line(rowId, sentenceIndex, normalized,
                english.trim(), arabic.trim()));
    }

    private static String extractSpeaker(String arabic) {
        if (arabic == null) return null;

        String text = arabic.trim();
        int colon = text.indexOf(':');
        if (colon < 1 || colon > 30) return null;

        String name = text.substring(0, colon).trim();
        if (name.isEmpty() || name.length() > 30) return null;
        return name;
    }

    public static String[] splitSentences(String text) {
        if (text == null || text.trim().isEmpty()) return new String[0];
        return SENTENCE_SPLIT.split(text.trim(), -1);
    }

    /**
     * Normalize case, Unicode compatibility forms, apostrophes, punctuation,
     * and whitespace while retaining word boundaries for token matching.
     */
    private static String normalize(String text) {
        if (text == null) return "";

        String value = Normalizer.normalize(text, Normalizer.Form.NFKC)
                .toLowerCase(Locale.ROOT)
                .replace('\u2019', '\'')
                .replace('\u2018', '\'')
                .replace('\u02BC', '\'')
                .replace("'", "");

        value = value.replaceAll("[^\\p{L}\\p{N}]+", " ");
        return value.replaceAll("\\s+", " ").trim();
    }

    /** Remove word boundaries for OCR that joins or splits adjacent words. */
    private static String compact(String normalized) {
        return normalized == null ? "" : normalized.replace(" ", "");
    }

    private static String[] splitTokens(String normalized) {
        if (normalized == null || normalized.isEmpty()) return new String[0];
        return normalized.split("\\s+");
    }

    private static int levenshtein(String a, String b) {
        if (a.equals(b)) return 0;
        if (a.isEmpty()) return b.length();
        if (b.isEmpty()) return a.length();

        // Keep the working row on the shorter string to reduce memory use.
        if (a.length() < b.length()) {
            String temp = a;
            a = b;
            b = temp;
        }

        int[] previous = new int[b.length() + 1];
        int[] current = new int[b.length() + 1];

        for (int j = 0; j <= b.length(); j++) previous[j] = j;

        for (int i = 1; i <= a.length(); i++) {
            current[0] = i;
            char ca = a.charAt(i - 1);

            for (int j = 1; j <= b.length(); j++) {
                int cost = ca == b.charAt(j - 1) ? 0 : 1;
                current[j] = Math.min(
                        Math.min(current[j - 1] + 1, previous[j] + 1),
                        previous[j - 1] + cost
                );
            }

            int[] swap = previous;
            previous = current;
            current = swap;
        }

        return previous[b.length()];
    }
}
