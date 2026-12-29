from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication, QDialog, QMenu, QTreeWidgetItem, QWidget

from GUI.Widgets.GameMakerDissect.Form.GameMakerDissectDialog import Ui_Dialog
from GUI.Utils import guiutils
from libpince import gmcore, utils
from tr.tr import TranslationConstants as tr

ROLE_KIND = Qt.ItemDataRole.UserRole  # "globals" | "instances" | "instance" | "variable"
ROLE_DATA = Qt.ItemDataRole.UserRole + 1  # GMInstance | dict (variable payload)
ROLE_LOADED = Qt.ItemDataRole.UserRole + 2  # bool, children populated

COL_NAME, COL_TYPE, COL_VALUE, COL_ADDRESS = range(4)


class GameMakerDissectDialog(QDialog, Ui_Dialog):
    add_to_table_requested = pyqtSignal(str, object, object)  # description, address-expr (str | PointerChainRequest), ValueType

    def __init__(self, parent: QWidget, runtime: gmcore.GameMakerRuntime) -> None:
        super().__init__(parent)
        self.setupUi(self)
        self.runtime = runtime
        self.treeWidget_GameMaker.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.treeWidget_GameMaker.itemExpanded.connect(self.treeWidget_GameMaker_item_expanded)
        self.treeWidget_GameMaker.customContextMenuRequested.connect(self.treeWidget_GameMaker_context_menu_requested)
        self.lineEdit_Search.textChanged.connect(self.lineEdit_Search_text_changed)
        self.pushButton_Refresh.clicked.connect(self.pushButton_Refresh_clicked)
        guiutils.center_to_parent(self)
        self.populate()

    def pushButton_Refresh_clicked(self) -> None:
        # The game may have recreated its globals (game_restart), so find the runner structures again
        gmcore.reset()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.runtime = gmcore.init_gamemaker()
        except gmcore.GameMakerError as error:
            self.treeWidget_GameMaker.clear()
            self.label_Status.setText(tr.GM_ERROR.format(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.populate()

    def populate(self) -> None:
        runner = "YYC" if self.runtime.is_yyc else "VM"
        self.label_Status.setText(tr.GM_STATUS.format(runner, self.runtime.variable_name_count))
        self.treeWidget_GameMaker.clear()
        for kind, label in (("globals", tr.GM_GLOBALS.format("…")), ("instances", tr.GM_INSTANCES)):
            item = self._lazy_item([label, "", "", ""], kind, None)
            self.treeWidget_GameMaker.addTopLevelItem(item)
        self.treeWidget_GameMaker.topLevelItem(0).setExpanded(True)
        self.resize_columns()

    def _lazy_item(self, columns: list[str], kind: str, data: object) -> QTreeWidgetItem:
        item = QTreeWidgetItem(columns)
        item.setData(COL_NAME, ROLE_KIND, kind)
        item.setData(COL_NAME, ROLE_DATA, data)
        item.setData(COL_NAME, ROLE_LOADED, False)
        item.addChild(QTreeWidgetItem(["", "", "", ""]))  # placeholder for the expand arrow
        return item

    def _add_variables(self, parent: QTreeWidgetItem, variables: list[gmcore.GMVariable], payload: dict) -> None:
        """Add variable rows. payload describes the container: description prefix, and for array elements
        the RValue that holds the outermost array plus the indices leading to this array."""
        for variable in variables:
            is_element = payload.get("array_root") is not None
            description = f"{payload['prefix']}{variable.name}" if is_element else f"{payload['prefix']}.{variable.name}"
            data = {
                "variable": variable,
                "description": description,
                "root": payload["array_root"] if is_element else variable.address,
                "indices": payload["indices"] + [variable.var_id] if is_element else [],
            }
            columns = [variable.name, gmcore.KIND_NAMES.get(variable.kind, "?"), variable.value, utils.upper_hex(hex(variable.address))]
            if variable.child:
                item = self._lazy_item(columns, "variable", data)
            else:
                item = QTreeWidgetItem(columns)
                item.setData(COL_NAME, ROLE_KIND, "variable")
                item.setData(COL_NAME, ROLE_DATA, data)
            parent.addChild(item)

    def treeWidget_GameMaker_item_expanded(self, item: QTreeWidgetItem) -> None:
        if item.data(COL_NAME, ROLE_LOADED) is not False:
            return
        item.setData(COL_NAME, ROLE_LOADED, True)
        item.takeChildren()  # drop placeholder
        kind = item.data(COL_NAME, ROLE_KIND)
        data = item.data(COL_NAME, ROLE_DATA)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if kind == "globals":
                variables = self.runtime.global_variables()
                item.setText(COL_NAME, tr.GM_GLOBALS.format(len(variables)))
                item.setText(COL_ADDRESS, utils.upper_hex(hex(self.runtime.global_object)))
                self._add_variables(item, variables, {"prefix": "global", "array_root": None, "indices": []})
            elif kind == "instances":
                self._populate_instances(item)
            elif kind == "instance":
                prefix = f"{data.object_name}({data.id})"
                self._add_variables(item, self.runtime.variables(data.address), {"prefix": prefix, "array_root": None, "indices": []})
            elif kind == "variable":
                variable: gmcore.GMVariable = data["variable"]
                if variable.kind == gmcore.KIND_ARRAY:
                    elements = self.runtime.array_elements(variable.child)
                    payload = {"prefix": data["description"], "array_root": data["root"], "indices": data["indices"]}
                    self._add_variables(item, elements, payload)
                    if not elements:
                        item.addChild(QTreeWidgetItem([tr.GM_NO_ELEMENTS, "", "", ""]))
                else:
                    # Struct/instance members have their own RValues, address table rows root there
                    payload = {"prefix": data["description"], "array_root": None, "indices": []}
                    self._add_variables(item, self.runtime.variables(variable.child), payload)
        finally:
            QApplication.restoreOverrideCursor()
        self.resize_columns()

    def _populate_instances(self, item: QTreeWidgetItem) -> None:
        instances = self.runtime.instances()
        item.setText(COL_NAME, tr.GM_INSTANCES_COUNT.format(len(instances)))
        groups: dict[str, list[gmcore.GMInstance]] = {}
        for instance in instances:
            groups.setdefault(instance.object_name, []).append(instance)
        for object_name, members in groups.items():
            group = QTreeWidgetItem([f"{object_name} ({len(members)})", "", "", ""])
            group.setData(COL_NAME, ROLE_KIND, "object")
            for instance in members:
                label = tr.GM_INSTANCE.format(instance.object_name, instance.id)
                group.addChild(self._lazy_item([label, "instance", "", utils.upper_hex(hex(instance.address))], "instance", instance))
            item.addChild(group)

    def resize_columns(self) -> None:
        for column in range(self.treeWidget_GameMaker.columnCount()):
            self.treeWidget_GameMaker.resizeColumnToContents(column)

    def lineEdit_Search_text_changed(self, text: str) -> None:
        text = text.lower()

        def filter_item(item: QTreeWidgetItem) -> bool:
            visible_child = False
            for i in range(item.childCount()):
                if filter_item(item.child(i)):
                    visible_child = True
            match = text in item.text(COL_NAME).lower()
            item.setHidden(not (match or visible_child) if text else False)
            return match or visible_child

        for i in range(self.treeWidget_GameMaker.topLevelItemCount()):
            filter_item(self.treeWidget_GameMaker.topLevelItem(i))

    def treeWidget_GameMaker_context_menu_requested(self, position: QPoint) -> None:
        item = self.treeWidget_GameMaker.itemAt(position)
        if item is None:
            return
        kind = item.data(COL_NAME, ROLE_KIND)
        data = item.data(COL_NAME, ROLE_DATA)
        if kind not in ("variable", "instance"):
            return
        menu = QMenu(self)
        action_table = None
        if kind == "variable" and gmcore.GameMakerRuntime.value_type(data["variable"].kind) is not None:
            action_table = menu.addAction(tr.ADD_TO_ADDRESS_LIST)
        action_copy_address = menu.addAction(tr.COPY_ADDRESS)
        action_copy_name = menu.addAction(tr.GM_COPY_NAME) if kind == "variable" else None
        chosen = menu.exec(self.treeWidget_GameMaker.viewport().mapToGlobal(position))
        if chosen is None:
            return
        if chosen == action_copy_address:
            QApplication.clipboard().setText(item.text(COL_ADDRESS))
        elif chosen == action_copy_name:
            QApplication.clipboard().setText(data["description"])
        elif chosen == action_table:
            variable: gmcore.GMVariable = data["variable"]
            expression = self.runtime.address_expression(data["root"], variable.kind, data["indices"])
            self.add_to_table_requested.emit(data["description"], expression, gmcore.GameMakerRuntime.value_type(variable.kind))
