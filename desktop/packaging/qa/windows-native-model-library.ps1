# Sourced only by the exact owned-HWND installed product QA. No network is
# used, no existing model root is accepted, and raw account paths stay local.
function Wait-ModelNamed {
    param ([string[]]$Names, [string[]]$Kinds)
    Wait-AppState {
        param($ExpectedNames,$ExpectedKinds)
        $matches = @()
        foreach ($name in $ExpectedNames) {
            $condition = [System.Windows.Automation.PropertyCondition]::new(
                [System.Windows.Automation.AutomationElement]::NameProperty,$name)
            foreach ($control in $automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)) {
                if (-not $control.Current.IsOffscreen -and
                    $ExpectedKinds -ccontains $control.Current.ControlType.ProgrammaticName) { $matches += $control }
            }
        }
        if ($matches.Count -gt 1) { throw 'The expected visible owned Models control was ambiguous.' }
        if ($matches.Count -eq 1) { $matches[0] }
    } 'unique visible Models control' -AppStateArguments @($Names,$Kinds)
}

function Invoke-ModelNativeClick {
    param ([string[]]$Names,[string[]]$Kinds)
    $target = Wait-ModelNamed $Names $Kinds
    $point = Find-VerifiedControlPoint $target $target.Current.Name
    [RustyQaKeys]::ClickOwnedPoint($window,$point.x,$point.y)
}

function Assert-PlainModelParent {
    param ([string]$Path)
    $directory = [IO.DirectoryInfo]::new($Path)
    while ($null -ne $directory) {
        if (-not $directory.Exists -or
            ($directory.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw 'A model QA directory was missing or redirected.'
        }
        $directory = $directory.Parent
    }
}

function Assert-ModelEmpty {
    $null = Wait-ModelNamed @('No managed model files are recorded here. Start by finding a model in the marketplace.') @('ControlType.Text')
    $separator = [char]0x00b7
    $null = Wait-ModelNamed @("Page 1 $separator 0 models shown $separator 0 B in listed files") @('ControlType.Text','ControlType.StatusBar')
}

function Invoke-InstalledModelLibrary {
    $proof = [ordered]@{schema=1;route='ModelsOnly';status='blocked';stage='hosted-private-account';
        modelDownload=$false;selectedWslTested=$false;inference=$false}
    $fixture=$null
    try {
        if ($env:GITHUB_ACTIONS -cne 'true' -or -not [IO.Directory]::Exists($env:RUNNER_TEMP) -or
            $env:RUSTY_QA_MODEL_LIBRARY -cne '1') { return $proof }
        $proof.stage='native-known-folder'
        $known=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
        if (-not [IO.Path]::IsPathRooted($known)) { return $proof }
        Assert-PlainModelParent $known
        $appData=Join-Path $known 'io.github.scooterlacroix.RustyStack'
        $modelRoot=Join-Path $appData 'models-v1'
        # First witness the ordinary, unmodified installation. Do not replace or
        # read an existing user's store, or manufacture a permissive app folder.
        if ([IO.File]::Exists($modelRoot) -or [IO.Directory]::Exists($modelRoot)) {return $proof}
        $proof.stage='installed-inference-menu'
        Invoke-ModelNativeClick @('Inference') @('ControlType.Button','ControlType.CheckBox','ControlType.TreeItem','ControlType.Group')
        $proof.stage='installed-model-link'
        Invoke-ModelNativeClick @('Model library Manage your local model files','Model library') @('ControlType.Hyperlink')
        $proof.stage='installed-model-library-route'
        $null=Wait-AppState {
            [RustyQaKeys]::AssertForeground($window)
            $route=Find-OwnedRouteTitle 'Model library'
            [RustyQaKeys]::AssertForeground($window)
            $route
        } 'real Models page heading'
        $proof.stage='initial-empty-native'
        $null=Wait-ModelNamed @('Model files belong to this Windows app, not to a WSL distribution.') @('ControlType.Text')
        Assert-ModelEmpty
        $proof.initialEmptyBeforeMarker=$true
        $proof.stage='disposable-known-folder-challenge'
        $challenge=$appData
        $proof.challengeLeaf='app-directory'
        if ([IO.Directory]::Exists($appData)) {
            Assert-PlainModelParent $appData
            $challenge=$modelRoot
            $proof.challengeLeaf='model-directory'
        }
        # DeleteOnClose is attached to this newly-created file handle, not a
        # later path lookup. Never create a directory or rewrite an existing ACL.
        $fixture=[IO.FileStream]::new(
            $challenge,[IO.FileMode]::CreateNew,[IO.FileAccess]::ReadWrite,
            ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete),256,[IO.FileOptions]::DeleteOnClose)
        $fixture.WriteByte(0x52)
        $fixture.Flush()
        $proof.stage='real-private-store-error'
        Invoke-ModelNativeClick @('Refresh library') @('ControlType.Button')
        $null=Wait-ModelNamed @('The local model library could not be read.') @('ControlType.Text')
        $fixture.Dispose()
        $fixture=$null
        if ([IO.File]::Exists($challenge) -or [IO.Directory]::Exists($challenge)) {return $proof}
        $proof.stage='real-private-empty-retry'
        Invoke-ModelNativeClick @('Retry local library') @('ControlType.Button')
        Assert-ModelEmpty
        $proof.stage='native-marketplace-no-search'
        Invoke-ModelNativeClick @('Browse marketplace') @('ControlType.Hyperlink')
        $proof.stage='installed-model-marketplace-route'
        $null=Wait-AppState {
            [RustyQaKeys]::AssertForeground($window)
            $route=Find-OwnedRouteTitle 'Model marketplace'
            [RustyQaKeys]::AssertForeground($window)
            $route
        } 'real Marketplace page heading'
        $proof.stage='native-marketplace-no-search'
        $null=Wait-ModelNamed @('Find models') @('ControlType.Button')
        Invoke-ModelNativeClick @('Open model library') @('ControlType.Hyperlink')
        Assert-ModelEmpty
        if ([IO.File]::Exists($modelRoot) -or [IO.Directory]::Exists($modelRoot)) {return $proof}
        $proof.status='verified'
        $proof.stage='complete'
        $proof.menu='owned-native-input'
        $proof.storageScope='known-folder-windows-local-app-data'
        $proof.expectedStoreReadRefused=$true
        $proof.recoveredEmptyCount=0
        $proof.storeCreatedOnRead=$false
        $proof.marketplace='form-present-no-search-submitted'
        return $proof
    } catch {
        # Do not persist PowerShell errors, Win32 paths, UIA or user data.
        return $proof
    } finally {
        if ($null -ne $fixture) { $fixture.Dispose() }
    }
}
