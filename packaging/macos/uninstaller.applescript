-- Uninstall Astro Album Control Center.app (built by build_app.sh with osacompile).
-- Sits next to the app in /Applications/Astro Album Control Center/.
--
-- Like the Windows uninstaller, an uninstall leaves NO TRACE: the program folder, all user data (photos, raw
-- captures in the stash, renders, settings, logs) and macOS's own leftovers for the app are deleted -- that is the
-- user's decision, made after two warnings. Anyone who wants to keep data moves it out of the data folder first
-- ("Show My Data" opens it).
use AppleScript version "2.4"
use framework "Foundation"
use scripting additions

property appName : "Astro Album Control Center"
property appID : "io.github.nfikes.astro-album-control-center"

on sizeOf(p)
	-- "142 MB", "1.3 GB", "0 bytes" (du -sk, formatted)
	try
		return do shell script "k=$( [ -e " & quoted form of p & " ] && du -sk " & quoted form of p & " 2>/dev/null | cut -f1 || echo 0 ); " & ¬
			"awk -v k=\"$k\" 'BEGIN{ if (k<1) print \"0 bytes\"; else if (k<1024) printf \"%d KB\", k; " & ¬
			"else if (k<1048576) printf \"%.0f MB\", k/1024; else printf \"%.1f GB\", k/1048576 }'"
	on error
		return "?"
	end try
end sizeOf

on run
	set homePath to POSIX path of (path to home folder) -- ends with "/"
	set libPath to homePath & "Library/Application Support/" & appName
	set rawPath to libPath & "/app/seestar_stash"
	set fm to current application's NSFileManager's defaultManager()

	-- 1. Where is the program? Never trust our own location: a downloaded (quarantined) uninstaller runs from a
	--    random read-only App Translocation copy, so "the folder I am in" is not the install folder.
	set progPaths to {}
	repeat with base in {"/Applications/", homePath & "Applications/"}
		set f to (base as text) & appName
		if (fm's fileExistsAtPath:(f & "/" & appName & ".app")) as boolean then
			set end of progPaths to f
			exit repeat
		end if
	end repeat
	if progPaths is {} then
		set u to current application's NSWorkspace's sharedWorkspace()'s URLForApplicationWithBundleIdentifier:appID
		if u is not missing value then
			set p to (u's |path|()) as text
			if p does not start with "/Volumes/" and p does not contain "/.Trash/" and p does not contain "AppTranslocation" then
				set parentPath to do shell script "dirname " & quoted form of p
				if (do shell script "basename " & quoted form of parentPath) is appName then
					set end of progPaths to parentPath
				else
					set end of progPaths to p
				end if
			end if
		end if
	end if

	-- 2. Everything the app and macOS keep for it (only paths that name the app or its bundle id)
	set tracePaths to {libPath, ¬
		homePath & "Library/Logs/" & appName, ¬
		homePath & "Library/Caches/" & appName, ¬
		homePath & "Library/Caches/" & appID, ¬
		homePath & "Library/HTTPStorages/" & appID, ¬
		homePath & "Library/WebKit/" & appID, ¬
		homePath & "Library/Saved Application State/" & appID & ".savedState", ¬
		homePath & "Library/Preferences/" & appID & ".plist", ¬
		homePath & "Library/Preferences/" & appID & ".uninstaller.plist"}
	set found to {}
	repeat with t in (progPaths & tracePaths)
		if (fm's fileExistsAtPath:(t as text)) as boolean then set end of found to (t as text)
	end repeat
	if found is {} then
		display dialog appName & " is not installed, and nothing of it is left on this Mac." buttons {"OK"} ¬
			default button "OK" with title "Uninstall " & appName
		return
	end if

	set libSize to sizeOf(libPath)
	set rawSize to sizeOf(rawPath)
	if progPaths is {} then
		set progText to "(the program is already gone)"
	else
		set progText to item 1 of progPaths
	end if

	-- Warning 1: what an uninstall means
	repeat
		set answer to button returned of (display dialog "Uninstall " & appName & " and ALL of its data?" & return & return & ¬
			"This deletes:" & return & ¬
			"•  the program: " & progText & return & ¬
			"•  your data (" & libSize & "): photos, RAW CAPTURES (stash: " & rawSize & "), renders, settings, pipelines and logs" & return & return & ¬
			"Nothing of the app is left afterwards. To keep any data, move it out of the data folder first: click Show My Data, move what you want to keep somewhere else, then run Uninstall again." ¬
			buttons {"Cancel", "Show My Data", "Continue…"} default button "Cancel" cancel button "Cancel" ¬
			with icon caution with title "Uninstall " & appName)
		if answer is "Show My Data" then
			do shell script "mkdir -p " & quoted form of libPath & " && open " & quoted form of libPath
			return
		end if
		if answer is "Continue…" then exit repeat
	end repeat

	-- Warning 2: last chance
	set sure to button returned of (display dialog "Last warning: delete " & appName & " and " & libSize & " of data permanently?" & return & return & ¬
		"Your raw captures (" & rawSize & "), photos and renders will be gone for good. This cannot be undone." ¬
		buttons {"Cancel", "Uninstall and Delete Everything"} default button "Cancel" cancel button "Cancel" ¬
		with icon stop with title "Uninstall " & appName)
	if sure is not "Uninstall and Delete Everything" then return

	-- Quit the app first if it is running (quitting it also stops its server)
	try
		if application id appID is running then
			tell application id appID to quit
			delay 3
		end if
	end try
	try
		do shell script "pkill -f " & quoted form of (libPath & "/app/src/serve.py") & " || true"
	end try

	-- Delete. Belt and braces: only absolute paths that name the app or its bundle id, never a bare folder.
	set failed to {}
	repeat with t in found
		set t to t as text
		if t starts with "/" and (t contains appName or t contains appID) and t is not "/" and t is not homePath then
			-- Finder rewrites .DS_Store in a folder it is showing, even mid-delete ("Directory not empty"): retry
			set lastErr to ""
			repeat 6 times
				try
					do shell script "rm -rf " & quoted form of t
				on error errMsg
					set lastErr to errMsg
				end try
				if not ((fm's fileExistsAtPath:t) as boolean) then exit repeat
				delay 0.5
			end repeat
			if (fm's fileExistsAtPath:t) as boolean then set end of failed to t & ": " & lastErr
		end if
	end repeat

	if failed is {} then
		display dialog appName & " has been uninstalled." & return & return & ¬
			"The program and all of its data were deleted (" & libSize & " freed). Nothing of it is left on this Mac." ¬
			buttons {"Done"} default button "Done" with title "Uninstall " & appName
	else
		set AppleScript's text item delimiters to return
		display dialog "Some items could not be deleted:" & return & return & (failed as text) & return & return & ¬
			"Drag them to the Trash in Finder instead." buttons {"OK"} default button "OK" with icon stop ¬
			with title "Uninstall " & appName
	end if
end run
