import base64
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


def mol_png(smiles, width=300, height=220, scale=1):

    mol = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if mol is None:
        return None
    scale = max(1, int(scale))
    drawer = rdMolDraw2D.MolDraw2DCairo(int(width * scale), int(height * scale))
    options = drawer.drawOptions()
    options.clearBackground = True
    options.bondLineWidth = max(1, round(1.8 * scale))
    options.maxFontSize = -1
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def png_data_uri(png):
    """PNG bytes -> data URI, the form Streamlit renders inside a dataframe."""
    return None if png is None else "data:image/png;base64," + base64.b64encode(png).decode()
