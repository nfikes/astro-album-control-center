-- Uninstall Astro Album Control Center.app (built by build_app.sh with osacompile).
-- Sits next to the app in /Applications/Astro Album Control Center/. Moves the app folder to the Trash and keeps
-- the library (photos, settings, logs) in ~/Library/Application Support/Astro Album Control Center.
use AppleScript version "2.4"
use framework "Foundation"
use scripting additions

property appName : "Astro Album Control Center"
property appID : "io.github.nfikes.astro-album-control-center"

on run
	-- Where is the app? Never trust our own location: a downloaded (quarantined) uninstaller runs from a random
	-- read-only App Translocation copy, so "the folder I am in" is not /Applications/Astro Album Control Center.
	set homePath to POSIX path of (path to home folder)
	set libPath to homePath & "Library/Application Support/" & appName
	set fm to current application's NSFileManager's defaultManager()
	set folderPath to missing value
	repeat with base in {"/Applications/", homePath & "Applications/"}
		set f to (base as text) & appName
		if (fm's fileExistsAtPath:(f & "/" & appName & ".app")) as boolean then
			set folderPath to f
			exit repeat
		end if
	end repeat
	if folderPath is missing value then
		-- installed somewhere else: ask Launch Services, but never act on a DMG, the Trash or a translocated copy
		set u to current application's NSWorkspace's sharedWorkspace()'s URLForApplicationWithBundleIdentifier:appID
		if u is not missing value then
			set p to (u's |path|()) as text
			if p does not start with "/Volumes/" and p does not contain "/.Trash/" and p does not contain "AppTranslocation" then
				set parentPath to do shell script "dirname " & quoted form of p
				if (do shell script "basename " & quoted form of parentPath) is appName then
					set folderPath to parentPath
				else
					set targets to {p}
				end if
			end if
		end if
	end if
	if folderPath is not missing value then
		set targets to {folderPath}
		set whatText to "the folder " & folderPath & " (the app and this uninstaller)"
	else
		try
			targets
			set whatText to item 1 of targets
		on error
			display dialog appName & " does not seem to be installed: it is not in your Applications folder." & return & return & ¬
				"Your library, if any, is in:" & return & libPath buttons {"OK"} default button "OK" with icon caution ¬
				with title "Uninstall " & appName
			return
		end try
	end if

	-- Warning 1: the program
	set answer to button returned of (display dialog "Uninstall " & appName & "?" & return & return & ¬
		"This moves " & whatText & " to the Trash." & return & return & ¬
		"Next you choose what happens to your data." ¬
		buttons {"Cancel", "Continue…"} default button "Cancel" cancel button "Cancel" with icon caution ¬
		with title "Uninstall " & appName)
	if answer is not "Continue…" then return

	-- Warning 2: the data. It never lived in the program folder on a Mac, so keeping it is the default and costs nothing.
	set hasLib to (fm's fileExistsAtPath:libPath) as boolean
	set removeLib to false
	if hasLib then
		set libSize to do shell script "du -sh " & quoted form of libPath & " 2>/dev/null | cut -f1"
		set rawPath to libPath & "/app/seestar_stash"
		set rawSize to do shell script "[ -d " & quoted form of rawPath & " ] && du -sh " & quoted form of rawPath & " 2>/dev/null | cut -f1 || echo 0"
		set dataAnswer to button returned of (display dialog "Your data: " & libSize & return & ¬
			"photos, raw captures (stash: " & rawSize & "), renders, settings, pipelines and logs, in:" & return & return & ¬
			libPath & return & return & ¬
			"It is kept outside the program folder, so uninstalling does not touch it. Keep it to use it again after a reinstall, or move it anywhere you like." ¬
			buttons {"Cancel", "Delete my data too…", "Keep my data"} default button "Keep my data" cancel button "Cancel" ¬
			with icon caution with title "Uninstall " & appName)
		if dataAnswer is "Delete my data too…" then
			-- Warning 3: really delete the data?
			set sure to button returned of (display dialog "Delete all your Astro Album Control Center data?" & return & return & ¬
				"This moves " & libSize & " to the Trash, including your RAW CAPTURES (" & rawSize & "), photos, renders and settings. " & ¬
				"Once you empty the Trash it cannot be recovered." & return & return & libPath ¬
				buttons {"Cancel", "Keep my data", "Delete my data"} default button "Keep my data" cancel button "Cancel" ¬
				with icon stop with title "Uninstall " & appName)
			if sure is "Delete my data" then set removeLib to true
		end if
	end if
	if removeLib then set end of targets to libPath

	-- Quit the app first if it is running (closing its window also stops its server)
	try
		if application id appID is running then
			tell application id appID to quit
			delay 2
		end if
	end try

	set failed to {}
	repeat with t in targets
		set u to current application's NSURL's fileURLWithPath:(t as text)
		if (fm's fileExistsAtPath:(t as text)) as boolean then
			set {ok, err} to fm's trashItemAtURL:u resultingItemURL:(missing value) |error|:(reference)
			if not (ok as boolean) then set end of failed to (t as text) & ": " & ((err's localizedDescription()) as text)
		end if
	end repeat

	if failed is {} then
		if removeLib then
			display dialog appName & " and your data were moved to the Trash." & return & return & ¬
				"Empty the Trash to free the space; until then everything can still be put back." buttons {"Done"} ¬
				default button "Done" with title "Uninstall " & appName
		else
			set msg to appName & " was moved to the Trash." & return & return
			if hasLib then set msg to msg & "Your data is kept in:" & return & libPath & return & return & ¬
				"A reinstall picks it up again. To remove it later, move that folder to the Trash."
			if hasLib then
				set btns to {"Show My Data", "Done"}
			else
				set btns to {"Done"}
			end if
			set b to button returned of (display dialog msg buttons btns default button "Done" ¬
				with title "Uninstall " & appName)
			if b is "Show My Data" then
				do shell script "open " & quoted form of libPath
			end if
		end if
	else
		set AppleScript's text item delimiters to return
		display dialog "Some items could not be moved to the Trash:" & return & return & (failed as text) & return & return & ¬
			"Drag them to the Trash in Finder instead." buttons {"OK"} default button "OK" with icon stop ¬
			with title "Uninstall " & appName
	end if
end run
